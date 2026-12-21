"""
사진 분별 프로그램 - 실행 파일
내 컴퓨터 안에서만 동작하는 작은 서버 + 앱 창(pywebview). pywebview가 없으면 브라우저로 열림.
"""
import io
import json
import os
import socket
import subprocess
import sys
import threading
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

import engine

APP_NAME = "사진 분별기"
STATE = {"session": None, "progress": {"phase": "idle"}, "export": {"phase": "idle"}, "window": None}
THUMBS = OrderedDict()
THUMB_LOCK = threading.Lock()


def jpeg_bytes(im, q=82):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return b.getvalue()


def cached(key, fn):
    with THUMB_LOCK:
        if key in THUMBS:
            THUMBS.move_to_end(key)
            return THUMBS[key]
    data = fn()
    with THUMB_LOCK:
        THUMBS[key] = data
        while len(THUMBS) > 3000:
            THUMBS.popitem(last=False)
    return data


def pick_folder():
    w = STATE.get("window")
    if w is not None:
        import webview
        kind = getattr(getattr(webview, "FileDialog", None), "FOLDER", None) or webview.FOLDER_DIALOG
        r = w.create_file_dialog(kind)
        if r:
            return r[0] if isinstance(r, (list, tuple)) else r
        return None
    # 앱 창 없이 실행했을 때(개발용): 별도 프로세스로 tkinter 대화상자
    code = ("import tkinter as t,tkinter.filedialog as f;r=t.Tk();r.withdraw();"
            "r.attributes('-topmost',True);print(f.askdirectory(title='사진 폴더 선택'))")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600).stdout.strip()
        return out or None
    except Exception:
        return None


def open_in_explorer(path):
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def run_analysis(folder, klass):
    s = engine.Session(folder, klass)
    STATE["session"] = s
    STATE["export"] = {"phase": "idle"}
    try:
        s.analyze()
    except Exception as e:
        traceback.print_exc()
        s.progress = {"phase": "error", "msg": "분석 중 오류: %s" % e}


def run_export(out_dir):
    s = STATE["session"]
    prog = {"phase": "export", "done": 0, "total": 0}
    STATE["export"] = prog
    try:
        s.export(out_dir, prog)
    except Exception as e:
        traceback.print_exc()
        prog.update(phase="error", msg="내보내기 오류: %s" % e)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", cache=False):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        try:
            self._get()
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": str(e)})

    def do_POST(self):
        try:
            self._post()
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": str(e)})

    def _get(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        s = STATE["session"]
        if u.path in ("/", "/index.html"):
            with open(os.path.join(engine.resource_dir(), "ui", "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if u.path == "/api/status":
            prog = s.progress if s else {"phase": "idle"}
            return self._send(200, {"progress": prog, "export": STATE["export"], "ready": bool(s and s.ready),
                                    "folder": s.folder if s else None, "klass": s.klass if s else None,
                                    "classes": engine.Roster.list_classes()})
        if u.path == "/api/view":
            return self._send(200, s.view())
        if u.path == "/api/roster":
            r = engine.Roster(q["klass"])
            return self._send(200, {"klass": r.klass, "people": [
                {"name": n, "avatar": p.get("avatar"), "n": len(p["embs"]), "updated": p.get("updated")}
                for n, p in sorted(r.people.items())]})
        if u.path == "/thumb":
            pid, size = int(q["id"]), int(q.get("s", 320))
            p = s.photos[pid]

            def mk():
                im = engine.load_image(p["path"], max_side=size)
                return jpeg_bytes(im)
            return self._send(200, cached(("t", p["path"], size), mk), "image/jpeg", cache=True)
        if u.path == "/face":
            pid, fi, size = int(q["id"]), int(q["f"]), int(q.get("s", 160))
            p = s.photos[pid]
            return self._send(200, cached(("f", p["path"], fi, size),
                                          lambda: jpeg_bytes(engine.face_crop(p, p["faces"][fi], size))),
                              "image/jpeg", cache=True)
        if u.path == "/full":
            pid = int(q["id"])
            p = s.photos[pid]

            def mk():
                im = engine.load_image(p["path"], max_side=1600)
                if q.get("boxes") == "1":
                    d = ImageDraw.Draw(im)
                    W, Hh = im.size
                    for f in p["faces"]:
                        x, y, w, h = f["box"]
                        col = (230, 70, 60) if f.get("closed") else (255, 210, 60)
                        d.rectangle([x * W, y * Hh, (x + w) * W, (y + h) * Hh], outline=col, width=4)
                return jpeg_bytes(im, 88)
            return self._send(200, mk(), "image/jpeg")
        self._send(404, {"error": "not found"})

    def _post(self):
        u = urlparse(self.path)
        b = self._body()
        s = STATE["session"]
        if u.path == "/api/pick_folder":
            return self._send(200, {"folder": pick_folder()})
        if u.path == "/api/start":
            folder, klass = b["folder"], (b.get("klass") or "").strip() or "기본반"
            if not os.path.isdir(folder):
                return self._send(400, {"error": "폴더를 찾을 수 없어요: %s" % folder})
            if s and s.progress.get("phase") in ("scan", "analyze", "group"):
                return self._send(400, {"error": "이미 분석 중이에요"})
            threading.Thread(target=run_analysis, args=(folder, klass), daemon=True).start()
            return self._send(200, {"ok": True})
        if u.path == "/api/cancel":
            if s:
                s.cancel = True
            return self._send(200, {"ok": True})
        if u.path == "/api/op":
            s.op(b)
            return self._send(200, {"ok": True})
        if u.path == "/api/reset":
            s.reset_state()
            return self._send(200, {"ok": True})
        if u.path == "/api/export":
            out = b.get("out") or (s.folder.rstrip("\\/") + "_정리")
            if STATE["export"].get("phase") == "export":
                return self._send(400, {"error": "이미 내보내는 중이에요"})
            threading.Thread(target=run_export, args=(out,), daemon=True).start()
            return self._send(200, {"ok": True, "out": out})
        if u.path == "/api/open":
            open_in_explorer(b["path"])
            return self._send(200, {"ok": True})
        if u.path == "/api/roster/delete_person":
            r = engine.Roster(b["klass"])
            r.people.pop(b["name"], None)
            r.save()
            return self._send(200, {"ok": True})
        if u.path == "/api/roster/delete_class":
            engine.Roster.delete_class(b["klass"])
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})


def free_port():
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def main():
    port = int(os.environ.get("PS_PORT") or free_port())
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/" % port
    print(APP_NAME, "실행 중:", url)
    if os.environ.get("PS_NO_WINDOW"):
        threading.Event().wait()
        return
    try:
        import webview
        STATE["window"] = webview.create_window(APP_NAME, url, width=1360, height=880, min_size=(1000, 640))
        webview.start()
    except Exception as e:
        print("앱 창을 열 수 없어 브라우저로 엽니다:", e)
        import webbrowser
        webbrowser.open(url)
        threading.Event().wait()


if __name__ == "__main__":
    main()
