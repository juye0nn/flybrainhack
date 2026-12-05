"""
Frame sources. One string picks the source:

  "0", "1"                         -> laptop webcam index (cv2.VideoCapture)
  "http://192.168.x.x:81/stream"   -> ESP32-S3 CameraWebServer MJPEG stream over WiFi
  "clip.mp4"                       -> video file
  "synthetic:loom_center"          -> built-in synthetic scene (no camera needed);
                                      "synthetic:all" loops every scene
"""
import threading
import time
import urllib.request

import numpy as np
import cv2


class MJPEGStream:
    """
    Minimal MJPEG reader for the ESP32 camera. Runs in a background thread and always
    returns the NEWEST frame (drops old ones) so latency stays low over WiFi.
    """

    def __init__(self, url, timeout=5):
        self.url, self.timeout = url, timeout
        self.frame, self.ok, self.running = None, False, True
        self.frames_received = 0
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < timeout:
            time.sleep(0.05)
        if self.frame is None:
            print(f"[MJPEGStream] no frame from {url} yet (check WiFi / IP / that the "
                  "ESP32 web page works in a browser)")

    def _loop(self):
        while self.running:
            try:
                # no proxy: the ESP32 is on the local network
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                stream = opener.open(self.url, timeout=self.timeout)
                buf = b""
                while self.running:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    a = buf.find(b"\xff\xd8")           # JPEG start
                    b = buf.find(b"\xff\xd9", a + 2)    # JPEG end
                    if a != -1 and b != -1:
                        jpg, buf = buf[a:b + 2], buf[b + 2:]
                        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            self.frame, self.ok = img, True
                            self.frames_received += 1
                    if len(buf) > 2_000_000:   # garbage protection
                        buf = b""
            except Exception as e:  # reconnect on WiFi hiccup
                print(f"[MJPEGStream] {e}; reconnecting...")
                self.ok = False
                time.sleep(1)

    def read(self):
        f = self.frame
        return (f is not None), (None if f is None else f.copy())

    def release(self):
        self.running = False


def open_source(spec, width=320, height=240):
    spec = str(spec)
    if spec.startswith("synthetic"):
        from .synthetic import SyntheticSource
        name = spec.split(":", 1)[1] if ":" in spec else "all"
        return SyntheticSource(name)
    if spec.startswith("http://") or spec.startswith("https://"):
        return MJPEGStream(spec)
    if spec.isdigit():
        cap = cv2.VideoCapture(int(spec))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open webcam {spec}. On Mac allow camera access for "
                             "Terminal/VS Code in System Settings > Privacy > Camera.")
        return cap
    cap = cv2.VideoCapture(spec)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video file {spec}")
    return cap


def resize_keep(frame, width=320):
    h, w = frame.shape[:2]
    if w == width:
        return frame
    return cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
