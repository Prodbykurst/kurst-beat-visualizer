#!/usr/bin/env python3
"""
app.py - Beat visualizer. Paleisk:  .venv/bin/python app.py (arba Paleisti.command)
Atsidarys puslapis http://127.0.0.1:8765 (veikia tik tavo kompiuteryje).
"""
import json, os, re, subprocess, sys, threading, time, traceback, uuid, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit

import engine
from analysis import BASE_DIR, RenderError, quick_info
from backgrounds import BACKGROUNDS
from styles import STYLES

PORT = 8765
OUT_DIR = os.path.join(BASE_DIR, "output")
UI = os.path.join(BASE_DIR, "ui.html")
UPLOADS = os.path.join(BASE_DIR, ".cache", "uploads")
EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".aif", ".aiff", ".mp4",
              ".jpg", ".jpeg", ".png", ".webp", ".mid", ".midi"}
MAX_UPLOAD = 300 * 1024 * 1024
ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
render_lock = threading.Lock()  # vienu metu tik vienas renderis
progress = {}  # darbo id -> procentai


def uploaded(name, required=False):
    """Įkelto failo id -> kelias diske."""
    path = os.path.join(UPLOADS, name or "")
    if name and re.fullmatch(r"[0-9a-f]{32}\.[a-z0-9]+", name) and os.path.isfile(path):
        return path
    if required or name:
        raise RenderError("Įkelk failą iš naujo.")
    return None


def clean_old_uploads():
    if os.path.isdir(UPLOADS):
        for name in os.listdir(UPLOADS):
            path = os.path.join(UPLOADS, name)
            if time.time() - os.path.getmtime(path) > 86400:
                os.remove(path)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json", headers=None):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") not in ALLOWED_HOSTS:
            return self.send(403, {"error": "forbidden"})
        path = urlsplit(self.path).path
        if path == "/":
            with open(UI, "rb") as f:
                return self.send(200, f.read(), "text/html; charset=utf-8")
        if path == "/styles":
            return self.send(200, {"styles": {k: v.name for k, v in STYLES.items()},
                                   "backgrounds": BACKGROUNDS})
        if path == "/progress":
            job = parse_qs(urlsplit(self.path).query).get("job", [""])[0]
            return self.send(200, {"percent": progress.get(job, 0)})
        if path.startswith("/video/"):
            return self.send_video(os.path.basename(unquote(path[7:])))
        self.send(404, {"error": "nerasta"})

    def send_video(self, name):
        full = os.path.join(OUT_DIR, name)
        if not name.endswith(".mp4") or not os.path.isfile(full):
            return self.send(404, {"error": "nerasta"})
        size = os.path.getsize(full)
        first, last, code = 0, size - 1, 200
        # Safari video grotuvui reikia dalinių užklausų (Range)
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if m and int(m[1]) < size:
            first, code = int(m[1]), 206
            if m[2]:
                last = min(int(m[2]), size - 1)
        with open(full, "rb") as f:
            f.seek(first)
            data = f.read(last - first + 1)
        headers = {"Accept-Ranges": "bytes"}
        if code == 206:
            headers["Content-Range"] = f"bytes {first}-{last}/{size}"
        try:
            self.send(code, data, "video/mp4", headers)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        url = urlsplit(self.path)
        # X-Visualizer antraštė neleidžia kitoms svetainėms siųsti failų į šią programą
        if self.headers.get("Host") not in ALLOWED_HOSTS or not self.headers.get("X-Visualizer"):
            return self.send(403, {"error": "forbidden"})
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        action = {"/upload": self.upload, "/analyze": self.analyze,
                  "/render": self.render, "/preview": self.preview}.get(url.path)
        if not action:
            return self.send(404, {"error": "nerasta"})
        try:
            self.send(200, action(q))
        except (RenderError, ValueError) as e:
            self.send(400, {"error": str(e)})
        except Exception as e:  # kad puslapis visada gautų aiškų atsakymą
            traceback.print_exc()
            self.send(500, {"error": f"{type(e).__name__}: {e}"})

    def upload(self, q):
        ext = os.path.splitext(q.get("name", ""))[1].lower()
        if ext not in EXTENSIONS:
            raise RenderError(f"Netinkamas failo tipas: {ext or '?'}")
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= MAX_UPLOAD:
            raise RenderError("Failas tuščias arba didesnis nei 300 MB.")
        os.makedirs(UPLOADS, exist_ok=True)
        name = uuid.uuid4().hex + ext
        with open(os.path.join(UPLOADS, name), "wb") as f:
            left = size
            while left:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    raise RenderError("Įkėlimas nutrūko.")
                f.write(chunk)
                left -= len(chunk)
        return {"id": name}

    def analyze(self, q):
        with render_lock:
            return quick_info(uploaded(q.get("audio"), required=True))

    def settings(self, q):
        """Formos laukai, bendri renderiui ir peržiūrai."""
        style, fmt = q.get("style", "orbit"), q.get("format", "9x16")
        if style not in STYLES or fmt not in engine.FORMATS:
            raise RenderError("Nežinomas stilius arba formatas.")
        return dict(
            style=style, fmt=fmt, background=q.get("background", "nebula"),
            image=uploaded(q.get("image")), midi=uploaded(q.get("midi")),
            title=q.get("title", ""), code=q.get("code", ""), hook=q.get("hook", ""),
            bpm=q.get("bpm", "").strip(), key=q.get("key", ""),
            start=max(0.0, float(q["start"])) if q.get("start") else None, length=int(float(q.get("length") or 0)),
            accent=q.get("accent", "#FF4B2B"), bg=q.get("bg", "#000000"),
            buildup=min(8, max(0, int(q.get("buildup") or 0))),
            credit_melody=q.get("credit_melody", ""), credit_bass=q.get("credit_bass", ""),
            credit_drums=q.get("credit_drums", ""),
            look=q.get("look") if q.get("look") in ("light", "dark", "fx") else "dark",
        )

    def render(self, q):
        audio = uploaded(q.get("audio"), required=True)
        options = self.settings(q)
        stem = os.path.splitext(os.path.basename(q.get("filename", "beat")))[0]
        stem = re.sub(r"[^\w\-]+", "_", stem)[:40] or "beat"
        name = f"{stem}_{options['style']}_{options['fmt']}_{time.strftime('%m%d_%H%M%S')}.mp4"
        job = q.get("job", "")
        chosen = []
        with render_lock:
            engine.render(audio, os.path.join(OUT_DIR, name),
                          pulse=q.get("pulse") == "1", use_stems=q.get("stems") == "1",
                          normalize=q.get("normalize") == "1",
                          on_progress=lambda percent: progress.__setitem__(job, percent),
                          on_start=chosen.append, **options)
        return {"url": "/video/" + quote(name), "name": name, "start": round(chosen[0], 1)}

    def preview(self, q):
        audio = uploaded(q.get("audio"), required=True)
        options = self.settings(q)
        cmd = [sys.executable, os.path.join(BASE_DIR, "preview.py"), audio]
        for key, value in options.items():
            if value not in (None, ""):
                cmd.append(f"--{key}={value}")
        subprocess.Popen(cmd)
        return {"ok": True}


def main():
    url = f"http://127.0.0.1:{PORT}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Programa jau veikia: {url}")
        webbrowser.open(url)
        return
    clean_old_uploads()
    print(f"Visualizer veikia: {url}\nSustabdyti: Ctrl+C")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSustabdyta.")


if __name__ == "__main__":
    main()
