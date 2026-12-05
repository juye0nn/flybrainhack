"""Fake ESP32-CAM MJPEG server (for testing without hardware).
   python tests/fake_esp32_stream.py  ->  http://127.0.0.1:8081/stream  (synthetic looming)"""
import sys, os, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2
from flydog.synthetic import SyntheticSource

BOUNDARY = "123456789000000000000987654321"


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace;boundary={BOUNDARY}")
        self.end_headers()
        src = SyntheticSource("all")
        try:
            while True:
                _, f = src.read()
                jpg = cv2.imencode(".jpg", f)[1].tobytes()
                self.wfile.write(f"\r\n--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                 f"Content-Length: {len(jpg)}\r\n\r\n".encode() + jpg)
                time.sleep(1 / 25)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8081
    print(f"serving http://127.0.0.1:{port}/stream")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
