#!/usr/bin/env python3
"""H3 Studio — servidor local. Só biblioteca padrão do Python (sem FastAPI).

    python server.py            # http://127.0.0.1:7860
    H3_ENGINE=demo python server.py   # testa a interface sem GPU
"""
import base64
import hmac
import json
import mimetypes
import os
import queue
import re
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import engine as engine_mod

# Se H3_TOKEN estiver definido, só entra quem abrir o link com ?token=... (vira cookie).
# Use sempre que expuser o servidor por túnel público (Colab/Kaggle).
TOKEN = os.environ.get("H3_TOKEN", "")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
UP = ROOT / "uploads"
STATIC = ROOT / "static"
HISTORY = OUT / "history.json"
MAX_BODY = 1024 * 1024 * 1024  # 1 GB

OUT.mkdir(exist_ok=True)
UP.mkdir(exist_ok=True)

ENGINE = engine_mod.make_engine()
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
QUEUE: "queue.Queue[str]" = queue.Queue()


def load_history():
    try:
        return json.loads(HISTORY.read_text("utf-8"))
    except Exception:
        return []


HIST = load_history()


def save_history():
    HISTORY.write_text(json.dumps(HIST, ensure_ascii=False, indent=1), "utf-8")


# ------------------------------------------------------------------ uploads
def save_upload(data_url: str, name: str, job_id: str) -> str:
    m = re.match(r"data:([^;,]+)?(;base64)?,(.*)$", data_url, re.S)
    if not m:
        raise ValueError("arquivo inválido")
    raw = base64.b64decode(m.group(3))
    ext = Path(name or "").suffix.lower() or (mimetypes.guess_extension(m.group(1) or "") or ".bin")
    ext = re.sub(r"[^.a-z0-9]", "", ext)[:8] or ".bin"
    path = UP / f"{job_id}_{uuid.uuid4().hex[:6]}{ext}"
    path.write_bytes(raw)
    return str(path)


def kind_of(name: str, mime: str) -> str:
    n = (name or "").lower()
    if (mime or "").startswith("video") or n.endswith((".mp4", ".mov", ".webm", ".mkv")):
        return "video"
    if (mime or "").startswith("audio") or n.endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg")):
        return "audio"
    return "image"


# -------------------------------------------------------------------- worker
def worker():
    while True:
        jid = QUEUE.get()
        job = JOBS[jid]
        job["status"], job["started"] = "running", time.time()

        def progress(frac, msg):
            job["progress"], job["message"] = round(float(frac), 3), msg

        try:
            res = ENGINE.run(job, OUT, progress)
            job.update(status="done", progress=1.0, message="pronto", result=res, finished=time.time())
            entry = {
                "id": jid, "created": job["created"], "took": round(job["finished"] - job["started"], 1),
                "params": job["params"], **res,
            }
            with LOCK:
                HIST.insert(0, entry)
                save_history()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job.update(status="error", error=f"{type(e).__name__}: {e}", finished=time.time())


threading.Thread(target=worker, daemon=True).start()


def public(job):
    keys = ("id", "status", "progress", "message", "error", "result", "created", "started", "params")
    out = {k: job.get(k) for k in keys}
    out["queue_position"] = None
    if job["status"] == "queued":
        waiting = [j for j in JOBS.values() if j["status"] == "queued"]
        waiting.sort(key=lambda j: j["created"])
        out["queue_position"] = waiting.index(job) + 1
    return out


# ------------------------------------------------------------------- handler
class Handler(BaseHTTPRequestHandler):
    server_version = "H3Studio/0.1"

    def log_message(self, fmt, *args):  # silencioso
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path):
        if not path.is_file():
            return self._json({"error": "não encontrado"}, 404)
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                else:
                    start = max(size - int(m.group(2)), 0)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                code = 206
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _auth(self) -> bool:
        if not TOKEN:
            return True
        same = lambda a, b: hmac.compare_digest(a.encode(), b.encode())  # noqa: E731
        u = urlparse(self.path)
        jar = {}
        for part in (self.headers.get("Cookie") or "").split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                jar[k.strip()] = v.strip()
        if same(jar.get("h3t", ""), TOKEN):
            return True
        if same((parse_qs(u.query).get("token") or [""])[0], TOKEN):
            self.send_response(302)
            self.send_header("Set-Cookie", f"h3t={TOKEN}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000")
            self.send_header("Location", u.path or "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        self._json({"error": "acesso negado: abra o link completo, com ?token=…"}, 401)
        return False

    @staticmethod
    def _safe(base: Path, rel: str):
        p = (base / rel).resolve()
        return p if base.resolve() in p.parents else None

    def do_GET(self):
        if not self._auth():
            return
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._file(STATIC / "index.html")
        if path.startswith("/outputs/"):
            p = self._safe(OUT, path[len("/outputs/"):])
            return self._file(p) if p and p.name != "history.json" else self._json({"error": "negado"}, 403)
        if path == "/api/status":
            return self._json({
                "engine": ENGINE.name, "description": ENGINE.description,
                "repo": getattr(ENGINE, "repo", None), "offload": getattr(ENGINE, "offload", None),
                "busy": any(j["status"] in ("queued", "running") for j in JOBS.values()),
            })
        if path == "/api/history":
            return self._json(HIST)
        m = re.match(r"/api/jobs/([a-f0-9]+)$", path)
        if m:
            job = JOBS.get(m.group(1))
            return self._json(public(job)) if job else self._json({"error": "job não existe"}, 404)
        self._json({"error": "rota inexistente"}, 404)

    def do_POST(self):
        if not self._auth():
            return
        if urlparse(self.path).path != "/api/generate":
            return self._json({"error": "rota inexistente"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._json({"error": "corpo inválido ou grande demais"}, 413)
            data = json.loads(self.rfile.read(n))
            mode = data.get("mode")
            if mode not in ("t2va", "fl2va", "ref2va", "image"):
                return self._json({"error": "modo inválido"}, 400)
            prompt = (data.get("prompt") or "").strip()
            if not prompt:
                return self._json({"error": "escreva um prompt"}, 400)

            jid = uuid.uuid4().hex[:12]
            files = {}
            if data.get("image"):
                files["image"] = save_upload(data["image"]["data"], data["image"].get("name"), jid)
            if data.get("last_image"):
                files["last_image"] = save_upload(data["last_image"]["data"], data["last_image"].get("name"), jid)
            refs = []
            for r in data.get("refs") or []:
                refs.append({
                    "kind": kind_of(r.get("name"), r.get("type")),
                    "name": r.get("name"),
                    "path": save_upload(r["data"], r.get("name"), jid),
                })
            if refs:
                files["refs"] = refs

            params = {
                "mode": mode, "prompt": prompt,
                "seconds": data.get("seconds"), "width": data.get("width"), "height": data.get("height"),
                "seed": data.get("seed"), "steps": data.get("steps"),
                "uploads": [Path(v).name for k, v in files.items() if isinstance(v, str)]
                + [r["name"] for r in refs],
            }
            job = {"id": jid, "status": "queued", "progress": 0.0, "message": "na fila", "created": time.time(),
                   "params": params, "files": files}
            JOBS[jid] = job
            QUEUE.put(jid)
            self._json({"id": jid})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    def do_DELETE(self):
        if not self._auth():
            return
        m = re.match(r"/api/history/([a-f0-9]+)$", urlparse(self.path).path)
        if not m:
            return self._json({"error": "rota inexistente"}, 404)
        with LOCK:
            for i, e in enumerate(HIST):
                if e["id"] == m.group(1):
                    (OUT / e["file"]).unlink(missing_ok=True)
                    HIST.pop(i)
                    save_history()
                    break
        self._json({"ok": True})


def main():
    host = os.environ.get("H3_HOST", "127.0.0.1")
    port = int(os.environ.get("H3_PORT", "7860"))
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"H3 Studio [{ENGINE.name}] em http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
