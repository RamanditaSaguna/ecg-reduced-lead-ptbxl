"""Local demo server. Listens on 127.0.0.1 only (this laptop), never on the network.

  python server.py            start, run the live check, open the browser
  Stop: press Control+C in this Terminal window, or close the window.

Live mode is used only if TensorFlow is 2.21.0 AND the live check passes (every pair below 0.001 from the saved
step 8 answers). Otherwise the page shows the saved answers and says why.
"""
import errno
import os
import http.server
import json
import socketserver
import sys
import threading
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8765
URL = f"http://{HOST}:{PORT}/index.html"
STATE = {"state": "checking", "reason": "", "check": None}
MODELS = {}


def checker():
    try:
        import check_live
        res, models = check_live.run_check(progress=lambda m: print("  ", m, flush=True))
        STATE["check"] = {k: v for k, v in res.items() if k != "per_pair"}
        if models:
            MODELS.update(models)
            STATE["state"] = "live"
        else:
            STATE["state"], STATE["reason"] = "saved", res["reason"]
        print("check:", "PASSED" if res["passed"] else "FAILED", res["worst"], res["reason"], f"({res['seconds']} s)", flush=True)
    except Exception as e:  # any failure -> saved mode, with the reason shown on the page
        STATE["state"], STATE["reason"] = "saved", f"pemeriksaan gagal: {e.__class__.__name__}: {e}"
        print("check failed:", e, flush=True)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(HERE), **k)

    def log_message(self, *a):  # keep the Terminal quiet
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        # Pages and data: the browser must ask again each time, so an older app.js or data.js is never shown.
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/status":
            return self.send_json({**STATE, "app": "ecg-ta-demo"})
        if u.path == "/api/predict":
            if STATE["state"] != "live":
                return self.send_json({"error": "live mode off"}, 409)
            try:
                import demo_core as dc
                q = urllib.parse.parse_qs(u.query)
                ecg_id, s = int(q["ecg_id"][0]), q["set"][0]
                x = dc.scale(dc.read_signal(ecg_id))
                p = dc.predict(MODELS[s], x[:, dc.SETS[s]])
                return self.send_json({"ecg_id": ecg_id, "set": s, "probs": [float(v) for v in p]})
            except Exception as e:
                return self.send_json({"error": f"{e.__class__.__name__}: {e}"}, 500)
        if u.path in ("/", ""):
            self.path = "/index.html"
        if not (u.path.startswith("/data/") or u.path.startswith("/fonts/") or u.path in ("/", "/index.html", "/app.js", "/style.css")):
            return self.send_json({"error": "not found"}, 404)   # models, records and code are not served
        return super().do_GET()


def already_ours():
    try:
        with urllib.request.urlopen(f"http://{HOST}:{PORT}/api/status", timeout=2) as r:
            return json.load(r).get("app") == "ecg-ta-demo"
    except Exception:
        return False


def main():
    print("Python:", sys.executable, flush=True)
    try:
        import tensorflow as tf
        print("TensorFlow:", tf.__version__, flush=True)
    except Exception as e:
        print("TensorFlow: tidak ada", e.__class__.__name__, flush=True)
    try:
        socketserver.ThreadingTCPServer.allow_reuse_address = True   # a quick restart works; a running program still blocks
        srv = socketserver.ThreadingTCPServer((HOST, PORT), Handler)
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            if already_ours():
                print("Demo sudah berjalan di jendela Terminal lain; membuka browser saja.", flush=True)
                if not os.environ.get("DEMO_NO_BROWSER"):
                    webbrowser.open(URL)
                return
            print(f"Port {PORT} dipakai program lain. Tutup program itu, atau buka index.html langsung (mode hasil tersimpan).", flush=True)
            sys.exit(1)
        raise
    srv.daemon_threads = True
    print(f"Server: {URL} (hanya laptop ini). Berhenti: tekan Control+C atau tutup jendela ini.", flush=True)
    threading.Thread(target=checker, daemon=True).start()
    if not os.environ.get("DEMO_NO_BROWSER"):   # set only when testing, so no browser window opens
        webbrowser.open(URL)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nServer berhenti.", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
