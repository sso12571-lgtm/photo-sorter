"""
사진 분별 엔진
- 사진을 한 번만 읽으면서 흔들림 점수, 얼굴 위치, 눈 감음, 얼굴 특징을 모두 기록
- 비슷한 연사 컷끼리 묶어서 베스트 한 장 고르기
- 얼굴별로 묶고, 반별 얼굴 명단과 비교해 이름 자동 지정
- 내보내기: 원본은 그대로, 정리 폴더에 복사 + 아이별 폴더는 하드링크
"""
import base64
import hashlib
import io
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # 아이폰 HEIC 사진 읽기
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

# ---------------------------------------------------------------- 설정값
ANALYZE_SIDE = 1600          # 분석용 이미지 긴 변
MIN_FACE_PX = 36             # 이보다 작은 얼굴은 '얼굴 있음'으로만 치고 아이 구분엔 안 씀
EYE_MIN_FACE_PX = 48         # 이보다 작은 얼굴은 눈 판정 생략
BLINK_CLOSED = 0.55          # 눈 감음 판정 기준 (0~1)
BLUR_THRESHOLD = 45.0        # 이보다 낮으면 흔들림/초점 나감
BURST_GAP_SEC = 3.0          # 연사로 볼 최대 시간 간격
BURST_SIM = 0.72             # 연사로 볼 최소 화면 유사도
BURST_SIM_NOTIME = 0.86      # 촬영시각이 없을 때 유사도 기준
MATCH_SIM = 0.40             # 명단과 같은 아이로 볼 최소 유사도
SURE_SIM = 0.50              # 이 이상이면 확실
CLUSTER_SIM = 0.45           # 처음 보는 얼굴끼리 묶는 기준
ROSTER_MAX_PER_PERSON = 60
IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"}


def resource_dir():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def data_dir():
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        d = os.path.join(base, "PhotoSorter")
    elif sys.platform == "darwin":
        d = os.path.expanduser("~/Library/Application Support/PhotoSorter")
    else:
        d = os.path.expanduser("~/.photosorter")
    os.makedirs(d, exist_ok=True)
    return d


MODELS = os.path.join(resource_dir(), "models")


def log_error(msg):
    try:
        with open(os.path.join(data_dir(), "error_log.txt"), "a", encoding="utf-8") as f:
            f.write(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------- 이미지 읽기
def _exif_time(im):
    try:
        ex = im.getexif()
        sub = ex.get_ifd(0x8769)
        dt = sub.get(36867) or ex.get(306)
        if not dt:
            return None
        t = time.mktime(time.strptime(str(dt).strip()[:19], "%Y:%m:%d %H:%M:%S"))
        ss = sub.get(37521)
        if ss:
            try:
                t += float("0." + str(ss).strip())
            except ValueError:
                pass
        return t
    except Exception:
        return None


def load_image(path, max_side=ANALYZE_SIDE, want_time=False):
    """PIL로 빠르게 읽기 (JPEG은 축소 디코딩), EXIF 회전 반영. RGB PIL 이미지 반환."""
    im = Image.open(path)
    t = _exif_time(im) if want_time else None
    try:
        im.draft("RGB", (max_side, max_side))
    except Exception:
        pass
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGB":
        im = im.convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BILINEAR)
    return (im, t) if want_time else im


# ---------------------------------------------------------------- 모델 (스레드별)
_tls = threading.local()


def _models():
    m = getattr(_tls, "m", None)
    if m is None:
        # 모델은 파일 경로 대신 메모리로 읽어서 넘김 (윈도우 사용자 이름이 한글이어도 안전)
        empty = np.array([], np.uint8)
        yb = np.fromfile(os.path.join(MODELS, "yunet.onnx"), np.uint8)
        sb = np.fromfile(os.path.join(MODELS, "sface.onnx"), np.uint8)
        try:
            det = cv2.FaceDetectorYN.create("onnx", yb, empty, (320, 320), 0.7, 0.3, 5000)
        except Exception:
            det = cv2.FaceDetectorYN.create(os.path.join(MODELS, "yunet.onnx"), "", (320, 320), 0.7, 0.3, 5000)
        try:
            rec = cv2.FaceRecognizerSF.create("onnx", sb, empty)
        except Exception:
            rec = cv2.FaceRecognizerSF.create(os.path.join(MODELS, "sface.onnx"), "")
        lm = None
        try:
            from mediapipe.tasks.python import BaseOptions, vision
            with open(os.path.join(MODELS, "face_landmarker.task"), "rb") as fh:
                lm_buf = fh.read()
            opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=lm_buf),
                output_face_blendshapes=True, num_faces=1)
            lm = vision.FaceLandmarker.create_from_options(opts)
        except Exception as e:  # 눈 판정 없이도 동작하게
            log_error("눈 판정 모델 로드 실패: %r" % e)
        m = {"det": det, "rec": rec, "lm": lm}
        _tls.m = m
    return m


def _blink(lm, rgb, box):
    """얼굴 주변을 잘라 눈 감음 정도(0~1)를 반환. 판정 불가면 None."""
    import mediapipe as mp
    H, W = rgb.shape[:2]
    x, y, w, h = box
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * 1.8
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
    if not res.face_blendshapes:
        return None
    d = {c.category_name: c.score for c in res.face_blendshapes[0]}
    l, r = d.get("eyeBlinkLeft"), d.get("eyeBlinkRight")
    if l is None or r is None:
        return None
    return float((l + r) / 2)


def sharpness(gray):
    """화면을 4x4로 나눠 가장 선명한 두 칸의 평균 (배경 아웃포커스에 덜 민감)"""
    h, w = gray.shape
    s = 1000.0 / max(h, w)
    g = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
    lap = cv2.Laplacian(g, cv2.CV_32F)
    hh, ww = lap.shape
    vals = []
    for i in range(4):
        for j in range(4):
            t = lap[i * hh // 4:(i + 1) * hh // 4, j * ww // 4:(j + 1) * ww // 4]
            if t.size:
                vals.append(float(t.var()))
    vals.sort(reverse=True)
    return float(np.mean(vals[:2])) if vals else 0.0


def signature(gray):
    g = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    return g.flatten()


def analyze_photo(path):
    m = _models()
    im, t = load_image(path, want_time=True)
    rgb = np.asarray(im)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    det = m["det"]
    det.setInputSize((W, H))
    _, rows = det.detect(bgr)
    faces = []
    if rows is not None:
        for row in rows:
            x, y, w, h = [float(v) for v in row[:4]]
            size = min(w, h)
            f = {"box": [x / W, y / H, w / W, h / H], "px": round(size, 1), "score": round(float(row[14]), 3),
                 "emb": None, "blink": None}
            if size >= MIN_FACE_PX:
                try:
                    al = m["rec"].alignCrop(bgr, row)
                    e = m["rec"].feature(al).flatten().astype(np.float32)
                    e /= (np.linalg.norm(e) + 1e-9)
                    f["emb"] = e
                except Exception:
                    pass
            if size >= EYE_MIN_FACE_PX and m["lm"] is not None:
                try:
                    f["blink"] = _blink(m["lm"], rgb, (x, y, w, h))
                except Exception:
                    pass
            faces.append(f)
    return {"w": W, "h": H, "time": t, "sharp": round(sharpness(gray), 1), "sig": signature(gray), "faces": faces}


# ---------------------------------------------------------------- 얼굴 묶기
def cluster_faces(E, quality, thr):
    """사진 수천 장에도 메모리를 적게 쓰는 묶기.
    큰 얼굴부터 보면서 닮은 묶음에 넣거나 새 묶음을 만들고, 두 번 다시 배정해서 다듬은 뒤,
    아주 닮은 묶음끼리는 합친다."""
    n = len(E)
    if n == 0:
        return np.zeros(0, int)
    order = np.argsort(-quality)
    sums = np.zeros((0, E.shape[1]), np.float32)
    C = sums.copy()
    lab = np.full(n, -1)
    for i in order:
        e = E[i]
        if len(C):
            s = C @ e
            j = int(np.argmax(s))
            if s[j] >= thr:
                lab[i] = j
                sums[j] += e
                C[j] = sums[j] / (np.linalg.norm(sums[j]) + 1e-9)
                continue
        lab[i] = len(C)
        sums = np.vstack([sums, e[None]])
        C = np.vstack([C, e[None]])
    for _ in range(2):  # 다듬기
        S = E @ C.T
        best = S.argmax(1)
        ok = S[np.arange(n), best] >= thr - 0.05
        lab = np.where(ok, best, lab)
        for j in range(len(C)):
            m = lab == j
            if m.any():
                v = E[m].sum(0)
                C[j] = v / (np.linalg.norm(v) + 1e-9)
    # 아주 닮은 묶음끼리 합치기 (보수적으로)
    alive = sorted(set(lab.tolist()))
    merged = True
    while merged and len(alive) > 1:
        merged = False
        Ca = C[alive]
        S = Ca @ Ca.T
        np.fill_diagonal(S, -1)
        a, b = np.unravel_index(np.argmax(S), S.shape)
        if S[a, b] >= thr + 0.12:
            ja, jb = alive[a], alive[b]
            lab[lab == jb] = ja
            v = E[lab == ja].sum(0)
            C[ja] = v / (np.linalg.norm(v) + 1e-9)
            alive.remove(jb)
            merged = True
    return lab


# ---------------------------------------------------------------- 직렬화
def _enc(a):
    return base64.b64encode(np.asarray(a, np.float16).tobytes()).decode()


def _dec(s):
    return np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32)


def rec_to_json(r):
    d = dict(r)
    d["sig"] = _enc(r["sig"])
    d["faces"] = [dict(f, emb=_enc(f["emb"]) if f["emb"] is not None else None) for f in r["faces"]]
    return d


def rec_from_json(d):
    d["sig"] = _dec(d["sig"])
    for f in d["faces"]:
        if f.get("emb"):
            e = _dec(f["emb"])
            f["emb"] = e / (np.linalg.norm(e) + 1e-9)
        else:
            f["emb"] = None
    return d


# ---------------------------------------------------------------- 반별 얼굴 명단
def _safe(name):
    return "".join(c for c in name if c not in '\\/:*?"<>|').strip() or "이름없음"


class Roster:
    def __init__(self, klass):
        self.klass = klass
        self.path = os.path.join(data_dir(), "rosters", _safe(klass) + ".json")
        self.people = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                raw = json.load(f)
            for name, p in raw.get("people", {}).items():
                self.people[name] = {"embs": [_dec(e) for e in p["embs"]], "avatar": p.get("avatar"),
                                     "updated": p.get("updated")}

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        raw = {"klass": self.klass, "people": {
            n: {"embs": [_enc(e) for e in p["embs"]], "avatar": p.get("avatar"), "updated": p.get("updated")}
            for n, p in self.people.items()}}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def matrix(self):
        names, embs = [], []
        for n, p in self.people.items():
            for e in p["embs"]:
                names.append(n)
                embs.append(e)
        return names, (np.stack(embs) if embs else np.zeros((0, 128), np.float32))

    def add(self, name, embs, avatar=None):
        p = self.people.setdefault(name, {"embs": [], "avatar": None, "updated": None})
        p["embs"] = (p["embs"] + list(embs))[-ROSTER_MAX_PER_PERSON:]
        if avatar:
            p["avatar"] = avatar
        p["updated"] = time.strftime("%Y-%m-%d")

    @staticmethod
    def list_classes():
        d = os.path.join(data_dir(), "rosters")
        if not os.path.isdir(d):
            return []
        return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))

    @staticmethod
    def delete_class(klass):
        p = os.path.join(data_dir(), "rosters", _safe(klass) + ".json")
        if os.path.exists(p):
            os.remove(p)


# ---------------------------------------------------------------- 작업 세션
def scan_folder(folder):
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                p = os.path.join(root, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                out.append({"rel": os.path.relpath(p, folder), "path": p, "size": st.st_size, "mtime": st.st_mtime})
    return out


class Session:
    """폴더 하나에 대한 분석 + 확인 상태"""

    def __init__(self, folder, klass):
        self.folder = os.path.abspath(folder)
        self.klass = klass
        key = hashlib.sha1(self.folder.encode("utf-8")).hexdigest()[:16]
        self.dir = os.path.join(data_dir(), "sessions", key)
        os.makedirs(self.dir, exist_ok=True)
        self.cache_path = os.path.join(self.dir, "analysis.jsonl")
        self.state_path = os.path.join(self.dir, "state.json")
        self.lock = threading.RLock()
        self.photos = []
        self.progress = {"phase": "idle", "done": 0, "total": 0, "msg": ""}
        self.clusters = {}   # key -> {name, ignored}
        self.ready = False
        self.cancel = False

    # ------------------------------------------------ 분석
    def _load_cache(self):
        cache = {}
        if os.path.exists(self.cache_path):
            with open(self.cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        cache[(d["rel"], d["size"], round(d["mtime"], 1))] = d
                    except Exception:
                        continue  # 중간에 꺼져서 잘린 줄은 무시
        return cache

    def analyze(self, workers=None):
        self.progress = {"phase": "scan", "done": 0, "total": 0, "msg": "사진 찾는 중"}
        files = scan_folder(self.folder)
        cache = self._load_cache()
        todo, recs = [], {}
        for i, f in enumerate(files):
            c = cache.get((f["rel"], f["size"], round(f["mtime"], 1)))
            if c and c.get("ok"):
                recs[i] = rec_from_json(c)
            else:
                todo.append(i)
        total = len(files)
        self.progress = {"phase": "analyze", "done": total - len(todo), "total": total,
                         "msg": "분석 중", "resumed": total - len(todo)}
        workers = workers or max(1, min(4, (os.cpu_count() or 2) - 1))
        wlock = threading.Lock()
        out = open(self.cache_path, "a", encoding="utf-8")

        def work(i):
            if self.cancel:
                return
            f = files[i]
            try:
                r = analyze_photo(f["path"])
                r["ok"] = True
            except Exception as e:
                import traceback
                log_error("%s\n%s" % (f["path"], traceback.format_exc()))
                r = {"ok": False, "err": "%s: %s" % (type(e).__name__, e), "w": 0, "h": 0, "time": None, "sharp": 0,
                     "sig": np.zeros(576, np.float32), "faces": []}
            r.update({"rel": f["rel"], "size": f["size"], "mtime": round(f["mtime"], 1)})
            with wlock:
                if r["ok"]:
                    out.write(json.dumps(rec_to_json(r), ensure_ascii=False) + "\n")
                    out.flush()
                recs[i] = r
                self.progress["done"] += 1

        try:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(work, todo))
        finally:
            out.close()
        if self.cancel:
            self.progress = {"phase": "cancelled", "done": 0, "total": total, "msg": "중단됨 (다시 시작하면 이어서 합니다)"}
            return
        self.progress.update(phase="group", msg="비슷한 컷 묶는 중")
        photos = []
        for i, f in enumerate(files):
            r = recs.get(i)
            if r is None:
                continue
            r["id"] = len(photos)
            r["path"] = f["path"]
            r["rel"] = f["rel"]
            if r.get("time") is None:
                r["time_src"] = "none"
            photos.append(r)
        self.photos = photos
        self._build()
        self._load_state()
        self.ready = True
        self.progress = {"phase": "done", "done": total, "total": total, "msg": "완료"}

    # ------------------------------------------------ 판정
    def _build(self):
        ph = self.photos
        for p in ph:
            p["blurry"] = p.get("ok", False) and p["sharp"] < BLUR_THRESHOLD
            closed = 0
            for f in p["faces"]:
                f["closed"] = f.get("blink") is not None and f["blink"] >= BLINK_CLOSED
                closed += f["closed"]
            p["closed"] = closed
            p["noface"] = len(p["faces"]) == 0

        # 연사 묶기: 촬영 순서대로 보고 바로 앞 컷과 시간·화면이 비슷하면 같은 묶음
        order = sorted(ph, key=lambda p: (p["time"] if p.get("time") is not None else float("inf"), p["rel"]))
        groups, cur = [], []
        for p in order:
            if cur:
                q = cur[-1]
                sim = float(np.dot(p["sig"], q["sig"]) / len(p["sig"]))
                if p.get("time") is not None and q.get("time") is not None:
                    same = abs(p["time"] - q["time"]) <= BURST_GAP_SEC and sim >= BURST_SIM
                else:
                    same = sim >= BURST_SIM_NOTIME
                if same:
                    cur.append(p)
                    continue
                groups.append(cur)
            cur = [p]
        if cur:
            groups.append(cur)

        for gi, g in enumerate(groups):
            def rank(p):  # 작을수록 좋음
                return (not p.get("ok", False), p["closed"], p["blurry"], -len(p["faces"]) if p["closed"] == 0 else 0,
                        -p["sharp"])
            best = min(g, key=rank)
            for p in g:
                p["group"] = gi
                p["group_size"] = len(g)
                if p is best:
                    bad = (not p.get("ok", False)) or p["closed"] > 0 or p["blurry"]
                    p["status"] = "check" if bad else "best"
                else:
                    p["status"] = "dup"
                p["auto_status"] = p["status"]
        self.groups = [[p["id"] for p in g] for g in groups]
        self._assign_faces()

    def _assign_faces(self):
        roster = Roster(self.klass)
        names, R = roster.matrix()
        faces = [(p, fi, f) for p in self.photos for fi, f in enumerate(p["faces"]) if f["emb"] is not None]
        for p in self.photos:
            for f in p["faces"]:
                f["label"] = None
                f["sure"] = True
        self.clusters = {}
        unmatched = []
        # 1) 명단과 비교
        if len(R):
            for p, fi, f in faces:
                sims = R @ f["emb"]
                best = {}
                for n, s in zip(names, sims):
                    best[n] = max(best.get(n, -1), float(s))
                ranked = sorted(best.items(), key=lambda kv: -kv[1])
                n1, s1 = ranked[0]
                s2 = ranked[1][1] if len(ranked) > 1 else -1
                if s1 >= MATCH_SIM:
                    f["label"] = "p:" + n1
                    f["sim"] = round(s1, 3)
                    f["sure"] = s1 >= SURE_SIM and (s1 - s2) >= 0.06
                else:
                    unmatched.append((p, fi, f))
            # 한 사진에 같은 아이가 둘이면 덜 닮은 쪽은 다시 분류
            for p in self.photos:
                seen = {}
                for fi, f in enumerate(p["faces"]):
                    if f["label"]:
                        if f["label"] in seen:
                            o = p["faces"][seen[f["label"]]]
                            loser = f if f.get("sim", 0) < o.get("sim", 0) else o
                            if loser is o:
                                seen[f["label"]] = fi
                            loser["label"] = None
                            unmatched.append((p, p["faces"].index(loser), loser))
                        else:
                            seen[f["label"]] = fi
            for n in roster.people:
                self.clusters["p:" + n] = {"name": n, "ignored": False, "known": True}
        else:
            unmatched = faces

        # 2) 처음 보는 얼굴끼리 묶기 (흔들린 사진 얼굴은 특징이 뭉개져서 나중에 가장 가까운 묶음에 붙임)
        weak = [(p, fi, f) for p, fi, f in unmatched if p.get("blurry")]
        unmatched = [(p, fi, f) for p, fi, f in unmatched if not p.get("blurry")]
        if not unmatched:
            unmatched, weak = weak, []
        if unmatched:
            E = np.stack([f["emb"] for _, _, f in unmatched])
            lab = cluster_faces(E, np.array([f["px"] for _, _, f in unmatched]), CLUSTER_SIM)
            # 큰 묶음부터 번호
            counts = {}
            for l in lab:
                counts[l] = counts.get(l, 0) + 1
            order = sorted(counts, key=lambda l: -counts[l])
            remap = {l: i + 1 for i, l in enumerate(order)}
            for (p, fi, f), l in zip(unmatched, lab):
                key = "c:%d" % remap[l]
                f["label"] = key
                if key not in self.clusters:
                    self.clusters[key] = {"name": None, "ignored": False, "known": False}
            # 묶음 중심과 거리로 확실/애매 판정
            for key in {f["label"] for _, _, f in unmatched}:
                members = [f for _, _, f in unmatched if f["label"] == key]
                c = np.mean([f["emb"] for f in members], axis=0)
                c /= np.linalg.norm(c) + 1e-9
                for f in members:
                    s = float(f["emb"] @ c)
                    f["sim"] = round(s, 3)
                    f["sure"] = len(members) == 1 or s >= 0.55
        # 3) 흔들린 사진 속 얼굴: 명단 인물 + 새 묶음 중 가장 닮은 쪽으로, '애매'로 표시
        if weak:
            cents = {}
            for p in self.photos:
                if p.get("blurry"):
                    continue
                for f in p["faces"]:
                    if f["label"] and f["emb"] is not None:
                        cents.setdefault(f["label"], []).append(f["emb"])
            keys = list(cents)
            C = np.stack([np.mean(cents[k], axis=0) / (np.linalg.norm(np.mean(cents[k], axis=0)) + 1e-9)
                          for k in keys]) if keys else None
            for p, fi, f in weak:
                if C is not None:
                    s = C @ f["emb"]
                    j = int(np.argmax(s))
                    if s[j] >= 0.28:
                        f["label"], f["sim"], f["sure"] = keys[j], round(float(s[j]), 3), False
                        continue
                n = 1 + max([int(k[2:]) for k in self.clusters if k.startswith("c:")] or [0])
                key = "c:%d" % n
                self.clusters[key] = {"name": None, "ignored": False, "known": False}
                f["label"], f["sure"] = key, False
        for p in self.photos:
            for f in p["faces"]:
                f["auto_label"] = f["label"]

    # ------------------------------------------------ 확인 상태 저장/복원
    def _state(self):
        return {
            "klass": self.klass,
            "clusters": self.clusters,
            "photos": {p["rel"]: {"status": p["status"],
                                  "labels": [f["label"] for f in p["faces"]],
                                  "sure": [f["sure"] for f in p["faces"]]} for p in self.photos},
        }

    def save_state(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._state(), f, ensure_ascii=False)
        os.replace(tmp, self.state_path)

    def _load_state(self):
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, encoding="utf-8") as f:
                st = json.load(f)
        except Exception:
            return
        if st.get("klass") != self.klass:
            return
        used = set()
        for p in self.photos:
            s = st["photos"].get(p["rel"])
            if not s or len(s["labels"]) != len(p["faces"]):
                continue
            p["status"] = s["status"]
            for f, l, su in zip(p["faces"], s["labels"], s["sure"]):
                f["label"], f["sure"] = l, su
                if l:
                    used.add(l)
        for k, v in st.get("clusters", {}).items():
            self.clusters[k] = v
        for k in used:
            self.clusters.setdefault(k, {"name": None, "ignored": False, "known": False})

    def reset_state(self):
        if os.path.exists(self.state_path):
            os.remove(self.state_path)
        self._build()

    # ------------------------------------------------ 화면용 데이터
    def view(self):
        with self.lock:
            counts = {}
            for p in self.photos:
                if p["status"] == "dup":
                    continue
                for f in p["faces"]:
                    if f["label"]:
                        counts[f["label"]] = counts.get(f["label"], 0) + 1
            clusters = []
            for k, c in self.clusters.items():
                n = counts.get(k, 0)
                if n == 0 and not c.get("known"):
                    continue
                cover = None
                best = -1
                for p in self.photos:
                    for fi, f in enumerate(p["faces"]):
                        if f["label"] == k and f["px"] > best:
                            best, cover = f["px"], [p["id"], fi]
                unsure = sum(1 for p in self.photos if p["status"] != "dup"
                             for f in p["faces"] if f["label"] == k and not f["sure"])
                clusters.append({"key": k, "name": c["name"], "ignored": c["ignored"], "known": c.get("known", False),
                                 "count": n, "unsure": unsure, "cover": cover})
            clusters.sort(key=lambda c: (c["ignored"], c["name"] is None, -(c["count"])))
            photos = [{"id": p["id"], "rel": p["rel"], "status": p["status"], "auto": p.get("auto_status"),
                       "group": p.get("group"), "gsize": p.get("group_size", 1), "blurry": p.get("blurry"),
                       "closed": p.get("closed", 0), "sharp": p.get("sharp"), "ok": p.get("ok", False),
                       "err": p.get("err"),
                       "w": p["w"], "h": p["h"],
                       "faces": [{"box": [round(v, 4) for v in f["box"]], "label": f["label"], "sure": f["sure"],
                                  "closed": f.get("closed", False), "px": f["px"],
                                  "blink": None if f.get("blink") is None else round(f["blink"], 2)}
                                 for f in p["faces"]]} for p in self.photos]
            return {"folder": self.folder, "klass": self.klass, "clusters": clusters, "photos": photos}

    # ------------------------------------------------ 사용자 조작
    def op(self, o):
        with self.lock:
            t = o["type"]
            if t == "set_status":
                for pid in o["ids"]:
                    self.photos[pid]["status"] = o["status"]
            elif t == "move_faces":   # [[pid, fi], ...] -> target key (None이면 '아이 아님')
                target = o.get("target")
                if target == "new":
                    n = 1 + max([int(k[2:]) for k in self.clusters if k.startswith("c:")] or [0])
                    target = "c:%d" % n
                    self.clusters[target] = {"name": None, "ignored": False, "known": False}
                for pid, fi in o["faces"]:
                    f = self.photos[pid]["faces"][fi]
                    f["label"] = target
                    f["sure"] = True
            elif t == "confirm":
                for pid, fi in o["faces"]:
                    self.photos[pid]["faces"][fi]["sure"] = True
            elif t == "rename":
                key, name = o["key"], (o["name"] or "").strip()
                if not name:
                    self.clusters[key]["name"] = None
                else:
                    other = next((k for k, c in self.clusters.items() if k != key and c["name"] == name), None)
                    if other:   # 같은 이름이 이미 있으면 합치기
                        self._merge(key, other)
                    else:
                        self.clusters[key]["name"] = name
            elif t == "merge":
                self._merge(o["src"], o["dst"])
            elif t == "ignore":
                self.clusters[o["key"]]["ignored"] = bool(o["value"])
            self.save_state()

    def _merge(self, src, dst):
        for p in self.photos:
            for f in p["faces"]:
                if f["label"] == src:
                    f["label"] = dst
        if not self.clusters[dst]["name"] and self.clusters[src]["name"]:
            self.clusters[dst]["name"] = self.clusters[src]["name"]
        if not self.clusters[src].get("known"):
            del self.clusters[src]

    # ------------------------------------------------ 내보내기
    def export(self, out_dir, progress):
        with self.lock:
            kept = [p for p in self.photos if p["status"] in ("best", "check")]
            names = {}
            for k, c in self.clusters.items():
                if c["ignored"]:
                    continue
                if c["name"]:
                    names[k] = _safe(c["name"])
            anon = {}
            for p in kept:
                for f in p["faces"]:
                    k = f["label"]
                    if k and k not in names and k in self.clusters and not self.clusters[k]["ignored"]:
                        anon.setdefault(k, "이름 미지정 %d" % (len(anon) + 1))
            folder_of = dict(names, **anon)

        dirs = {"best": "1. 베스트컷", "check": "2. 확인 필요", "kids": "3. 아이별", "noface": "4. 얼굴 없음"}
        os.makedirs(out_dir, exist_ok=True)
        used = {}

        def uniq(d, fn):
            key = (d, fn.lower())
            if key not in used:
                used[key] = 1
                return fn
            used[key] += 1
            b, e = os.path.splitext(fn)
            return "%s_%d%s" % (b, used[key], e)

        links = 0
        copies = 0
        total = len(kept)
        progress.update(phase="export", done=0, total=total, msg="내보내는 중")
        for i, p in enumerate(kept):
            base = dirs["best"] if p["status"] == "best" else dirs["check"]
            d = os.path.join(out_dir, base)
            os.makedirs(d, exist_ok=True)
            fn = uniq(d, os.path.basename(p["rel"]))
            main = os.path.join(d, fn)
            if not os.path.exists(main):
                shutil.copy2(p["path"], main)
                copies += 1
            targets = []
            if p["noface"]:
                targets.append(os.path.join(out_dir, dirs["noface"]))
            for f in p["faces"]:
                k = f["label"]
                if k in folder_of:
                    targets.append(os.path.join(out_dir, dirs["kids"], folder_of[k]))
            for td in dict.fromkeys(targets):
                os.makedirs(td, exist_ok=True)
                dst = os.path.join(td, uniq(td, os.path.basename(p["rel"])))
                if os.path.exists(dst):
                    continue
                try:
                    os.link(main, dst)   # 하드링크: 용량 추가 없음
                    links += 1
                except OSError:
                    shutil.copy2(main, dst)
                    copies += 1
            progress["done"] = i + 1

        # 명단 업데이트: 이름 붙은 아이 얼굴을 기억
        with self.lock:
            roster = Roster(self.klass)
            for k, folder in names.items():
                name = self.clusters[k]["name"]
                fs = [(p, f) for p in kept for f in p["faces"] if f["label"] == k and f["emb"] is not None]
                if not fs:
                    continue
                fs.sort(key=lambda pf: -pf[1]["px"])
                step = max(1, len(fs) // 20)
                embs = [f["emb"] for _, f in fs[::step][:20]]
                p0, f0 = fs[0]
                roster.add(name, embs, avatar=face_jpeg_b64(p0, f0, 96))
            roster.save()
            # 이름 붙은 묶음은 이제 명단 인물로 전환
            for k in list(names):
                if k.startswith("c:"):
                    newk = "p:" + self.clusters[k]["name"]
                    if newk in self.clusters:
                        self._merge(k, newk)
                    else:
                        for p in self.photos:
                            for f in p["faces"]:
                                if f["label"] == k:
                                    f["label"] = newk
                        self.clusters[newk] = dict(self.clusters.pop(k), known=True)
            self.save_state()
        progress.update(phase="exported", msg="완료", out=out_dir, links=links, copies=copies, kids=len(folder_of))


# ---------------------------------------------------------------- 썸네일
def face_crop(p, f, size=160):
    im = load_image(p["path"], max_side=ANALYZE_SIDE)
    W, H = im.size
    x, y, w, h = f["box"]
    cx, cy, s = (x + w / 2) * W, (y + h / 2) * H, max(w * W, h * H) * 1.6
    box = (int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2)))
    c = im.crop(box)
    c.thumbnail((size, size), Image.BILINEAR)
    return c


def face_jpeg_b64(p, f, size=96):
    try:
        c = face_crop(p, f, size)
        b = io.BytesIO()
        c.save(b, "JPEG", quality=80)
        return base64.b64encode(b.getvalue()).decode()
    except Exception:
        return None
