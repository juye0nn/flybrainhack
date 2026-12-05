"""Browser buttons for the dog: python run_dog.py --ui  ->  http://localhost:8000

Buttons queue the same one-letter commands as the keyboard prompt in live.py
(h = remember home, m = wander, g = go home, l = landmark + back, w/a/d, v, q).
Stop ends the running action after the current skill. Only the Python standard library.
"""
import json
import math
import queue
import sys
import threading
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .agent import ABORT

LOGS = Path(__file__).resolve().parent.parent / "logs"
NAMES = {"h": "remembering home", "m": "wandering", "g": "going home", "l": "landmark + back",
         "w": "walk", "a": "turn left", "d": "turn right", "v": "looking"}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Fly-brain dog</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:-apple-system,system-ui,sans-serif;max-width:760px;margin:20px auto;padding:0 12px;color:#222}
h1{font-size:22px;margin:0 0 4px} .sub{color:#666;margin:0 0 14px}
.row{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
button{font-size:16px;padding:12px 16px;border:0;border-radius:10px;background:#e9eef6;cursor:pointer}
button.big{background:#2f6fde;color:#fff} button.stop{background:#d9363e;color:#fff}
button:disabled{opacity:.45;cursor:default}
#state{font-size:18px;margin:12px 0} #state b{color:#2f6fde}
pre{background:#111;color:#cfe;padding:10px;border-radius:8px;height:220px;overflow:auto;font-size:12px}
img{max-width:100%;border-radius:8px;margin-top:8px}
</style></head><body>
<h1>Fly-brain dog</h1><p class="sub">Path integration + compass from the FlyWire central complex</p>
<div class="row">
 <button class="big" data-k="h">1. Remember home</button>
 <button class="big" data-k="m">2. Wander</button>
 <button class="big" data-k="g">3. Go home</button>
 <button class="big" data-k="l">Landmark + back</button>
</div>
<div class="row">
 <button data-k="w">Walk</button><button data-k="a">Turn left</button>
 <button data-k="d">Turn right</button><button data-k="v">What do you see?</button>
 <button class="stop" id="stop">Stop</button><button data-k="q">Quit</button>
</div>
<div id="state">...</div>
<pre id="log"></pre>
<div id="mapbox"></div>
<script>
let lastMap="";
document.querySelectorAll("button[data-k]").forEach(b=>b.onclick=()=>fetch("/cmd?k="+b.dataset.k));
document.getElementById("stop").onclick=()=>fetch("/stop");
async function tick(){
 try{
  const s=await (await fetch("/status")).json();
  let t=s.busy?("Doing: <b>"+s.busy+"</b>"):"Ready";
  if(s.home_dist!==null) t+=" &nbsp;·&nbsp; home is "+s.home_dist.toFixed(2)+" m away, "+
     Math.abs(s.home_turn).toFixed(0)+"&deg; to the "+(s.home_turn>=0?"left":"right");
  if(s.quit) t="Stopped. You can close this tab.";
  document.getElementById("state").innerHTML=t;
  document.querySelectorAll("button[data-k]").forEach(b=>b.disabled=!!s.busy||s.quit);
  const L=document.getElementById("log"); const atEnd=L.scrollTop+L.clientHeight>=L.scrollHeight-5;
  L.textContent=s.log.join("\\n"); if(atEnd) L.scrollTop=L.scrollHeight;
  if(s.map && s.map!==lastMap){lastMap=s.map;
   document.getElementById("mapbox").innerHTML='<b>Map of the last way home</b><br><img src="/map.png?'+encodeURIComponent(s.map)+'">';}
 }catch(e){document.getElementById("state").textContent="(program not running)";}
 setTimeout(tick,700);
}
tick();
</script></body></html>"""


class _Tee:
    """Copy everything printed into the UI log as well as the terminal."""

    def __init__(self, out, lines):
        self.out, self.lines, self.buf = out, lines, ""

    def write(self, s):
        self.out.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.lines.append(line)
        return len(s)

    def flush(self):
        self.out.flush()

    def __getattr__(self, k):
        return getattr(self.out, k)


class UI:
    def __init__(self, port, nav):
        self.nav, self.port = nav, port
        self.keys = queue.Queue()
        self.busy = None
        self.quit = False
        self.log = deque(maxlen=300)
        sys.stdout = _Tee(sys.stdout, self.log)
        ui = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/":
                    return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                if u.path == "/cmd":
                    k = parse_qs(u.query).get("k", [""])[0][:1]
                    if k in "hmglwadvq" and k and not ui.busy:
                        ui.busy = NAMES.get(k, "quitting")
                        ui.keys.put(k)
                        return self._send(200, b'{"ok":true}', "application/json")
                    return self._send(409, b'{"ok":false,"why":"busy or unknown"}', "application/json")
                if u.path == "/stop":
                    ABORT.set()
                    print("Stop pressed: ending after the current step")
                    return self._send(200, b'{"ok":true}', "application/json")
                if u.path == "/status":
                    return self._send(200, json.dumps(ui.status()).encode(), "application/json")
                if u.path == "/map.png":
                    m = ui.latest_map()
                    if m:
                        return self._send(200, m.read_bytes(), "image/png")
                return self._send(404, b"not found", "text/plain")

        self.server = ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def latest_map(self):
        maps = sorted((LOGS / "runs").glob("*/map.png"), key=lambda p: p.stat().st_mtime)
        return maps[-1] if maps else None

    def status(self):
        dist = turn = None
        try:
            d, hdir = self.nav.home_vector()
            dist = float(d)
            turn = math.degrees(math.atan2(math.sin(hdir - self.nav.heading), math.cos(hdir - self.nav.heading)))
        except Exception:
            pass
        m = self.latest_map()
        return {"busy": self.busy, "quit": self.quit, "home_dist": dist, "home_turn": turn,
                "log": list(self.log)[-80:], "map": str(m.stat().st_mtime) if m else ""}

    def next_key(self):
        k = self.keys.get()
        if k == "q":
            self.quit = True
            self.busy = None
        return k

    def idle(self):
        self.busy = None


def start_ui(port, nav, open_browser=True):
    ui = UI(port, nav)
    url = f"http://localhost:{port}"
    print(f"control page: {url}  (Ctrl+C here also quits)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    return ui
