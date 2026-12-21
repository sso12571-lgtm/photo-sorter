"""
사진 분별 엔진 (v2)
1. 사진마다 주인공 찾기: 제일 큰 얼굴 기준, 크기·초점이 비슷하면 같이 찍은 주인공, 확 작거나 흐리면 배경
2. 주인공 얼굴로 아이별 분류 (혼자 또렷하게 나온 컷부터 묶음을 만들고 나머지를 맞춰 넣음)
3. 얼굴 + 옷(같은 날 안에서) 더블 체크
4. 비슷한 연사 컷 중 베스트: 핀 → 눈 뜸 → 수평 순서. 눈 감음/아래 보기로 버리지 않음
5. 내보내기: 베스트만 정리 폴더로 복사, 아이별 폴더는 하드링크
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
CACHE_VERSION = 4
ANALYZE_SIDE = 1600          # 분석용 이미지 긴 변
MIN_FACE_PX = 36             # 주인공이 되려면 최소 이 크기(분석 이미지 기준 px)
EYE_MIN_FACE_PX = 48         # 이보다 작은 얼굴은 눈 판정 생략
BLINK_CLOSED = 0.55          # 눈 감음 판정 기준 (0~1)
LOOKDOWN = 0.25              # 이 이상 아래를 보면 눈 감음으로 치지 않음
COSUBJECT_SIZE = 0.65        # 주인공 얼굴의 이 비율 이상 크기면 같이 찍은 주인공 후보
COSUBJECT_FOCUS = 0.45       # 그리고 초점이 주인공의 이 비율 이상이면 같이 찍은 주인공
GROUP_MIN = 4                # 초점 맞은 얼굴이 이 수 이상이면 단체사진
GROUP_SIZE = 0.40            # 단체사진에선 주인공 얼굴의 이 비율 이상이면 모두 주인공
FACE_BLUR = 18.0             # 주인공 얼굴 선명도가 이보다 낮으면 핀 나감
PHOTO_BLUR = 45.0            # 얼굴 없는 사진의 흔들림 기준
TILT_OK = 3.0                # 이 각도(도) 이하면 수평 맞음
BURST_GAP_SEC = 3.0          # 연사로 볼 최대 시간 간격
BURST_SIM = 0.72             # 연사로 볼 최소 화면 유사도
BURST_SIM_NOTIME = 0.86      # 촬영시각이 없을 때 유사도 기준
MATCH_SIM = 0.40             # 명단과 같은 아이로 볼 최소 유사도
SURE_SIM = 0.50              # 이 이상이면 확실
CLUSTER_SIM = 0.45           # (예전 방식) 얼굴만으로 묶는 기준
PEOPLE_SIM = 0.56            # 얼굴+옷을 섞은 점수로 같은 아이로 묶는 기준
FACE_W = 0.5                 # 같은 날 사진에서 얼굴 점수 비중 (나머지는 옷)
CLOTH_SURE = 0.80            # 옷 색이 이만큼 비슷하면 같은 옷
CLOTH_MARGIN = 0.12          # 다른 아이 옷보다 이만큼 더 비슷해야 옷으로 판단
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
            opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=lm_buf),
                                                output_face_blendshapes=True, num_faces=1)
            lm = vision.FaceLandmarker.create_from_options(opts)
        except Exception as e:  # 눈 판정 없이도 동작하게
            log_error("눈 판정 모델 로드 실패: %r" % e)
        m = {"det": det, "rec": rec, "lm": lm}
        _tls.m = m
    return m


def _eyes(lm, rgb, box):
    """얼굴 주변을 잘라 (눈 감음 정도, 아래 보는 정도) 반환. 판정 불가면 (None, None)"""
    import mediapipe as mp
    H, W = rgb.shape[:2]
    x, y, w, h = box
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * 1.8
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None, None
    crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
    if not res.face_blendshapes:
        return None, None
    d = {c.category_name: c.score for c in res.face_blendshapes[0]}
    blink = (d.get("eyeBlinkLeft", 0) + d.get("eyeBlinkRight", 0)) / 2
    down = (d.get("eyeLookDownLeft", 0) + d.get("eyeLookDownRight", 0)) / 2
    return float(blink), float(down)


def sharpness(gray):
    """화면을 4x4로 나눠 가장 선명한 두 칸의 평균"""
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


def face_sharpness(gray, box):
    """얼굴 부분만 같은 크기(96px)로 맞춰 선명도 측정 → 얼굴끼리 초점 비교 가능"""
    H, W = gray.shape
    x, y, w, h = box
    x0, y0 = int(max(0, x + w * 0.15)), int(max(0, y + h * 0.15))
    x1, y1 = int(min(W, x + w * 0.85)), int(min(H, y + h * 0.85))
    c = gray[y0:y1, x0:x1]
    if c.size < 16:
        return 0.0
    c = cv2.resize(c, (96, 96), interpolation=cv2.INTER_AREA if c.shape[0] > 96 else cv2.INTER_LINEAR)
    return float(cv2.Laplacian(c, cv2.CV_32F).var())


def cloth_hist(hsv, box):
    """얼굴 바로 아래 몸통 부분의 색 분포 (옷 비교용)"""
    H, W = hsv.shape[:2]
    x, y, w, h = box
    cx = x + w / 2
    # 책상·그림 종이가 덜 들어가게 목 바로 아래 가슴 부분만
    x0, x1 = int(max(0, cx - w * 0.95)), int(min(W, cx + w * 0.95))
    y0, y1 = int(min(H, y + h * 1.15)), int(min(H, y + h * 2.3))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    reg = hsv[y0:y1, x0:x1]
    hist = cv2.calcHist([reg], [0, 1, 2], None, [12, 4, 3], [0, 180, 0, 256, 0, 256]).flatten()
    n = np.linalg.norm(hist)
    return (hist / n).astype(np.float32) if n > 0 else None


_HOG = cv2.HOGDescriptor((64, 64), (32, 32), (16, 16), (16, 16), 9)


def hair_desc(gray, box):
    """머리 모양(길이·앞머리·묶음) 특징: 얼굴을 가리고 머리 주변 윤곽만 본다"""
    H, W = gray.shape
    x, y, w, h = box
    cx = x + w / 2
    x0, x1 = int(max(0, cx - w)), int(min(W, cx + w))
    y0, y1 = int(max(0, y - h * 0.7)), int(min(H, y + h))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    reg = gray[y0:y1, x0:x1].copy()
    reg[max(0, int(y - y0 + h * 0.25)):int(y - y0 + h), max(0, int(x - x0 + w * 0.1)):int(x - x0 + w * 0.9)] = int(reg.mean())
    d = _HOG.compute(cv2.resize(reg, (64, 64))).flatten()
    n = np.linalg.norm(d)
    return (d / n).astype(np.float32) if n > 0 else None


def tilt_angle(gray):
    """긴 직선들이 수평/수직에서 얼마나 기울었는지 (도). 직선이 없으면 None"""
    h, w = gray.shape
    s = 800.0 / max(h, w)
    g = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(g, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80, minLineLength=int(min(g.shape) * 0.25), maxLineGap=6)
    if lines is None:
        return None
    devs, wts = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        d = min(a, abs(a - 90), abs(a - 180))
        if d <= 12:  # 수평·수직에 가까운 선만
            devs.append(d)
            wts.append(np.hypot(x2 - x1, y2 - y1))
    if not devs:
        return None
    return float(np.average(devs, weights=wts))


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
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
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
                 "fsharp": round(face_sharpness(gray, (x, y, w, h)), 1), "emb": None, "blink": None, "down": None,
                 "cloth": None, "hair": None}
            if size >= MIN_FACE_PX * 0.8:
                try:
                    al = m["rec"].alignCrop(bgr, row)
                    e = m["rec"].feature(al).flatten().astype(np.float32)
                    f["emb"] = e / (np.linalg.norm(e) + 1e-9)
                except Exception:
                    pass
                f["cloth"] = cloth_hist(hsv, (x, y, w, h))
                f["hair"] = hair_desc(gray, (x, y, w, h))
            if size >= EYE_MIN_FACE_PX and m["lm"] is not None:
                try:
                    f["blink"], f["down"] = _eyes(m["lm"], rgb, (x, y, w, h))
                except Exception:
                    pass
            faces.append(f)
    return {"v": CACHE_VERSION, "w": W, "h": H, "time": t, "sharp": round(sharpness(gray), 1),
            "tilt": tilt_angle(gray), "sig": signature(gray), "faces": faces}


# ---------------------------------------------------------------- 얼굴 묶기
def cluster_faces(E, priority, thr):
    """메모리를 적게 쓰는 묶기. priority가 큰 얼굴(혼자 또렷하게 나온 큰 얼굴)부터 묶음을 만들고,
    두 번 다시 배정해서 다듬은 뒤, 아주 닮은 묶음끼리 합친다."""
    n = len(E)
    if n == 0:
        return np.zeros(0, int)
    order = np.argsort(-priority)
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
    for _ in range(2):
        S = E @ C.T
        best = S.argmax(1)
        ok = S[np.arange(n), best] >= thr - 0.05
        lab = np.where(ok, best, lab)
        for j in range(len(C)):
            msk = lab == j
            if msk.any():
                v = E[msk].sum(0)
                C[j] = v / (np.linalg.norm(v) + 1e-9)
    alive = sorted(set(lab.tolist()))
    while len(alive) > 1:
        Ca = C[alive]
        S = Ca @ Ca.T
        np.fill_diagonal(S, -1)
        a, b = np.unravel_index(np.argmax(S), S.shape)
        if S[a, b] < thr + 0.12:
            break
        ja, jb = alive[a], alive[b]
        lab[lab == jb] = ja
        v = E[lab == ja].sum(0)
        C[ja] = v / (np.linalg.norm(v) + 1e-9)
        alive.remove(jb)
    return lab


AMB = "amb"   # 애매한 얼굴 모음


def cluster_people(items):
    """items: [(photo, face_idx, face)]. 얼굴 유사도에, 같은 날 찍은 사진이면 옷 유사도를 섞어서
    평균 연결로 묶는다 (한 묶음이 눈덩이처럼 커지지 않게). 같은 사진 속 얼굴끼리는 절대 안 묶음.
    반환: (묶음 번호 배열, 각 얼굴이 자기 묶음과 닮은 정도)"""
    n = len(items)
    if n == 1:
        return np.array([0]), np.array([1.0])
    E = np.stack([f["emb"] for _, _, f in items])
    S = E @ E.T
    days = [_day(p) for p, _, _ in items]
    has_c = [f.get("cloth") is not None for _, _, f in items]
    if any(has_c):
        Cm = np.stack([f["cloth"] if f.get("cloth") is not None else np.zeros_like(
            next(ff["cloth"] for _, _, ff in items if ff.get("cloth") is not None)) for _, _, f in items])
        CS = Cm @ Cm.T
        hc = np.array(has_c)
        dd = np.array(days)
        same = (dd[:, None] == dd[None, :]) & hc[:, None] & hc[None, :]
        hh = np.array([f.get("hair") is not None and f.get("fsharp", 0) >= FACE_BLUR * 2 for _, _, f in items])  # 흐린 얼굴은 머리 모양 안 봄
        if hh.any():
            # 같은 날: 얼굴 + 옷 + 머리 모양 (트리플 체크). 머리 점수는 0.85~1 범위를 0~1로 펼쳐 씀
            Hm = np.stack([f["hair"] if f.get("hair") is not None else np.zeros(324, np.float32) for _, _, f in items])
            HS = np.clip((Hm @ Hm.T - 0.85) / 0.15, 0, 1)
            both = same & hh[:, None] & hh[None, :]
            S = np.where(both, 0.45 * S + 0.35 * CS + 0.20 * HS,
                         np.where(same, FACE_W * S + (1 - FACE_W) * CS, S))
        else:
            S = np.where(same, FACE_W * S + (1 - FACE_W) * CS, S)
    pids = np.array([p["id"] for p, _, _ in items])
    S[pids[:, None] == pids[None, :]] = -1.0     # 같은 사진 속 두 얼굴은 다른 아이
    np.fill_diagonal(S, 1.0)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    D = np.clip(1.0 - S, 0, 2)
    Z = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(Z, t=1.0 - PEOPLE_SIM, criterion="distance") - 1
    conf = np.zeros(n)
    for l in set(lab.tolist()):
        idx = np.where(lab == l)[0]
        if len(idx) == 1:
            conf[idx] = 0.0
            continue
        sub = S[np.ix_(idx, idx)]
        conf[idx] = (sub.sum(1) - 1.0) / (len(idx) - 1)
    return lab, conf


# ---------------------------------------------------------------- 직렬화
def _enc(a):
    return base64.b64encode(np.asarray(a, np.float16).tobytes()).decode()


def _dec(s):
    return np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32)


def rec_to_json(r):
    d = dict(r)
    d["sig"] = _enc(r["sig"])
    d["faces"] = [dict(f, emb=_enc(f["emb"]) if f["emb"] is not None else None,
                       cloth=_enc(f["cloth"]) if f.get("cloth") is not None else None,
                       hair=_enc(f["hair"]) if f.get("hair") is not None else None) for f in r["faces"]]
    return d


def rec_from_json(d):
    d["sig"] = _dec(d["sig"])
    for f in d["faces"]:
        if f.get("emb"):
            e = _dec(f["emb"])
            f["emb"] = e / (np.linalg.norm(e) + 1e-9)
        else:
            f["emb"] = None
        f["cloth"] = _dec(f["cloth"]) if f.get("cloth") else None
        f["hair"] = _dec(f["hair"]) if f.get("hair") else None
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
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not d.endswith("_정리"))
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


def _day(p):
    t = p.get("time")
    return time.strftime("%Y-%m-%d", time.localtime(t)) if t else "?"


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
        self.groups = []
        self.progress = {"phase": "idle", "done": 0, "total": 0, "msg": ""}
        self.clusters = {}   # key -> {name, ignored, known}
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
                        if d.get("v") != CACHE_VERSION:
                            continue  # 예전 버전 분석 결과는 다시 분석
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
                r = {"ok": False, "err": "%s: %s" % (type(e).__name__, e), "w": 0, "h": 0, "time": None,
                     "sharp": 0, "tilt": None, "sig": np.zeros(576, np.float32), "faces": []}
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
        self.progress.update(phase="group", msg="주인공 찾고 아이별로 나누는 중")
        photos = []
        for i, f in enumerate(files):
            r = recs.get(i)
            if r is None:
                continue
            r["id"] = len(photos)
            r["path"] = f["path"]
            r["rel"] = f["rel"]
            photos.append(r)
        self.photos = photos
        self._build()
        self._load_state()
        try:
            self.sync_roster()   # 이 폴더에서 붙여둔 이름을 명단에도 반영
        except Exception as e:
            log_error("명단 저장 실패: %r" % e)
        self.ready = True
        self.progress = {"phase": "done", "done": total, "total": total, "msg": "완료"}

    # ------------------------------------------------ 판정
    def _subjects(self, p):
        """주인공 얼굴 표시: 제일 큰 얼굴 기준, 크기·초점이 비슷하면 같이 찍은 주인공"""
        fs = p["faces"]
        for f in fs:
            f["subject"] = False
        cands = [f for f in fs if f["px"] >= MIN_FACE_PX]
        if not cands:
            return
        main = max(cands, key=lambda f: f["px"])
        focused = [f for f in cands if f["fsharp"] >= main["fsharp"] * COSUBJECT_FOCUS]
        # 단체사진: 초점 맞은 얼굴이 여럿이면 앞줄·뒷줄 크기 차이가 있어도 모두 주인공
        group = [f for f in focused if f["px"] >= main["px"] * GROUP_SIZE]
        is_group = len(group) >= GROUP_MIN
        for f in cands:
            if f is main:
                f["subject"] = True
            elif is_group and f in group:
                f["subject"] = True
            elif f["px"] >= main["px"] * COSUBJECT_SIZE and f in focused:
                f["subject"] = True

    def _build(self):
        ph = self.photos
        for p in ph:
            p["manual"] = []     # 선생님이 직접 아이에게 넣은 사진 (얼굴 없이)
            self._subjects(p)
            subs = [f for f in p["faces"] if f["subject"]]
            p["subs"] = len(subs)
            closed = 0
            for f in p["faces"]:
                f["closed"] = (f.get("blink") is not None and f["blink"] >= BLINK_CLOSED
                               and (f.get("down") or 0) < LOOKDOWN)
                if f["subject"]:
                    closed += f["closed"]
            p["closed"] = closed
            if subs:  # 핀 판정은 주인공 얼굴 기준
                p["focus"] = min(f["fsharp"] for f in subs)
                p["blurry"] = p.get("ok", False) and (p["focus"] < FACE_BLUR or p["sharp"] < PHOTO_BLUR * 0.5)
            else:
                p["focus"] = p["sharp"] / 3.0
                p["blurry"] = p.get("ok", False) and p["sharp"] < PHOTO_BLUR
            p["tilted"] = p.get("tilt") is not None and p["tilt"] > TILT_OK
            p["noface"] = not subs

        # 연사 묶기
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

        # 베스트: 핀 → 눈 뜸 → 수평 → 더 선명
        def rank(p):
            return (not p.get("ok", False), p["blurry"], p["closed"], p["tilted"], -p["focus"])
        for gi, g in enumerate(groups):
            best = min(g, key=rank)
            for p in g:
                p["group"] = gi
                p["group_size"] = len(g)
                if p is best:
                    p["status"] = "check" if (not p.get("ok", False)) or p["blurry"] else "best"
                else:
                    p["status"] = "dup"
                p["auto_status"] = p["status"]
        self.groups = [[p["id"] for p in g] for g in groups]
        self._assign_faces()

    def _assign_faces(self):
        roster = Roster(self.klass)
        self._roster_base = {n: list(p["embs"]) for n, p in roster.people.items()}
        self._avatars = {n: p.get("avatar") for n, p in roster.people.items()}
        self._written = set()
        names, R = roster.matrix()
        for p in self.photos:
            for f in p["faces"]:
                f["label"], f["sure"], f["how"], f["sim"] = None, True, None, None
        subj = [(p, fi, f) for p in self.photos for fi, f in enumerate(p["faces"])
                if f["subject"] and f["emb"] is not None]
        self.clusters = {k: v for k, v in self.clusters.items() if v.get("known")}
        unmatched = []
        # 1) 명단과 비교
        if len(R):
            for n in roster.people:
                self.clusters["p:" + n] = {"name": n, "ignored": False, "known": True}
            for p, fi, f in subj:
                sims = R @ f["emb"]
                best = {}
                for n, s in zip(names, sims):
                    best[n] = max(best.get(n, -1), float(s))
                ranked = sorted(best.items(), key=lambda kv: -kv[1])
                n1, s1 = ranked[0]
                s2 = ranked[1][1] if len(ranked) > 1 else -1
                if s1 >= MATCH_SIM:
                    f["label"], f["sim"] = "p:" + n1, round(s1, 3)
                    f["sure"] = s1 >= SURE_SIM and (s1 - s2) >= 0.06
                    f["how"] = "face"
                else:
                    unmatched.append((p, fi, f))
        else:
            unmatched = list(subj)

        # 2) 처음 보는 얼굴: 얼굴 + (같은 날이면) 옷을 같이 보고 묶기
        if unmatched:
            lab, conf = cluster_people(unmatched)
            counts = {}
            for l in lab:
                if l >= 0:
                    counts[l] = counts.get(l, 0) + 1
            nxt = 1 + max([int(k[2:]) for k in self.clusters if k.startswith("c:")] or [0])
            remap = {}
            for l in sorted(counts, key=lambda l: -counts[l]):
                if counts[l] >= 2:
                    remap[l] = "c:%d" % nxt
                    nxt += 1
            for (p, fi, f), l, cf in zip(unmatched, lab, conf):
                if l in remap:
                    f["label"], f["how"], f["sim"] = remap[l], "face", round(float(cf), 3)
                    f["sure"] = bool(cf >= PEOPLE_SIM + 0.06)
                    self.clusters.setdefault(remap[l], {"name": None, "ignored": False, "known": False})
                else:   # 혼자 떨어진 얼굴은 '애매한 얼굴'로
                    f["label"], f["how"], f["sure"] = AMB, "face", False

        # 3) 한 사진에 같은 아이가 둘이면 덜 닮은 쪽은 애매
        for p in self.photos:
            seen = {}
            for f in p["faces"]:
                if f["label"] and f["label"] != AMB:
                    if f["label"] in seen:
                        o = seen[f["label"]]
                        loser = f if (f["sim"] or 0) < (o["sim"] or 0) else o
                        loser["sure"] = False
                        if loser is o:
                            seen[f["label"]] = f
                    else:
                        seen[f["label"]] = f

        self.clusters[AMB] = {"name": None, "ignored": False, "known": False}
        # 4) 옷 더블 체크 (같은 날 안에서만)
        for p in self.photos:
            for f in p["faces"]:
                f["cloth_note"] = None
        self._cloth_check()
        self._cloth_split()
        for p in self.photos:
            for f in p["faces"]:
                f["auto_label"] = f["label"]

    def _cloth_split(self):
        """같은 날 같은 아이로 묶였는데 옷이 확연히 다른 사진은 '옷이 달라요'로 표시 (닮은 다른 아이일 수 있음)"""
        groups = {}
        for p in self.photos:
            for f in p["faces"]:
                if f["label"] and f["label"] != AMB and f["subject"] and f.get("cloth") is not None and f.get("how") == "face":
                    groups.setdefault((_day(p), f["label"]), []).append(f)
        for fs in groups.values():
            if len(fs) < 2:
                continue
            cents, members = [], []
            for f in sorted(fs, key=lambda f: -f["px"]):
                for ci, c in enumerate(cents):
                    if float(c @ f["cloth"]) >= 0.75:
                        members[ci].append(f)
                        break
                else:
                    cents.append(f["cloth"])
                    members.append([f])
            if len(members) < 2:
                continue
            members.sort(key=len, reverse=True)
            tie = len(members[0]) == len(members[1])
            if tie:
                continue
            for grp in members[1:]:   # 옷이 다른 소수는 애매한 얼굴로 보냄
                for f in grp:
                    f["label"], f["sure"] = AMB, False
                    f["cloth_note"] = "옷이 달라요"

    def _cloth_check(self):
        # 날짜별·아이별 옷 색 평균 (확실한 얼굴만)
        prof = {}
        for p in self.photos:
            d = _day(p)
            for f in p["faces"]:
                if f["label"] and f["sure"] and f.get("cloth") is not None and f["subject"]:
                    prof.setdefault((d, f["label"]), []).append(f["cloth"])
        P = {k: (lambda m: m / (np.linalg.norm(m) + 1e-9))(np.mean(v, axis=0)) for k, v in prof.items() if len(v) >= 2}
        by_day = {}
        for (d, lab), v in P.items():
            by_day.setdefault(d, {})[lab] = v
        for p in self.photos:
            day = by_day.get(_day(p))
            if not day:
                continue
            labs = list(day)
            M = np.stack([day[l] for l in labs])
            for f in p["faces"]:
                if not f["subject"] or f.get("cloth") is None:
                    continue
                s = M @ f["cloth"]
                order = np.argsort(-s)
                top, ts = labs[order[0]], float(s[order[0]])
                second = float(s[order[1]]) if len(labs) > 1 else 0.0
                distinct = ts >= CLOTH_SURE and ts - second >= CLOTH_MARGIN
                if f["label"] is None or (f["how"] == "face" and not f["sure"]):
                    # 얼굴로 애매하면 옷으로 판단
                    if distinct:
                        f["label"], f["how"], f["sure"] = top, "cloth", True
                        f["cloth_note"] = "옷으로 판단"
                elif f["label"] in day and distinct and top != f["label"]:
                    own = float(M[labs.index(f["label"])] @ f["cloth"])
                    if ts - own >= CLOTH_MARGIN:
                        f["sure"] = False
                        f["cloth_note"] = "옷이 달라요"

    # ------------------------------------------------ 확인 상태 저장/복원
    def _state(self):
        return {
            "v": CACHE_VERSION,
            "klass": self.klass,
            "clusters": self.clusters,
            "photos": {p["rel"]: {"status": p["status"], "manual": p.get("manual", []),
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
            return   # 예전 버전에서 작업한 이름도 그대로 이어받음 (얼굴 찾는 방식은 같아서 순서가 같음)
        used = set()
        for p in self.photos:
            s = st["photos"].get(p["rel"])
            if not s or len(s["labels"]) != len(p["faces"]):
                continue
            p["status"] = s["status"]
            p["manual"] = list(s.get("manual", []))
            used.update(p["manual"])
            for f, l, su in zip(p["faces"], s["labels"], s["sure"]):
                f["label"], f["sure"] = l, su
                if l:
                    used.add(l)
        for k, v in st.get("clusters", {}).items():
            self.clusters[k] = v
        for k in used:
            self.clusters.setdefault(k, {"name": None, "ignored": False, "known": False})
        self.clusters.setdefault(AMB, {"name": None, "ignored": False, "known": False})

    # ------------------------------------------------ 화면용 데이터
    def view(self):
        with self.lock:
            kept = lambda p: p["status"] in ("best", "check")
            counts, unsure_n, cover = {}, {}, {}
            for p in self.photos:
                if not kept(p):
                    continue
                for k in p.get("manual", []):
                    counts[k] = counts.get(k, 0) + 1
                for fi, f in enumerate(p["faces"]):
                    k = f["label"]
                    if not k:
                        continue
                    counts[k] = counts.get(k, 0) + 1
                    if not f["sure"]:
                        unsure_n[k] = unsure_n.get(k, 0) + 1
                    if k not in cover or (p["subs"] == 1 and f["px"] > cover[k][2]):
                        cover[k] = (p["id"], fi, f["px"] if p["subs"] == 1 else 0)
            clusters = []
            for k, c in self.clusters.items():
                n = counts.get(k, 0)
                if n == 0 and not c.get("known"):
                    continue
                if k == AMB:
                    continue
                clusters.append({"key": k, "name": c["name"], "ignored": c["ignored"], "known": c.get("known", False),
                                 "count": n, "unsure": unsure_n.get(k, 0),
                                 "cover": list(cover[k][:2]) if k in cover else None})
            clusters.sort(key=lambda c: (c["ignored"], c["name"] is None, -(c["count"])))
            photos = [{"id": p["id"], "rel": p["rel"], "status": p["status"], "auto": p.get("auto_status"),
                       "group": p.get("group"), "gsize": p.get("group_size", 1), "blurry": p.get("blurry"),
                       "closed": p.get("closed", 0), "tilted": p.get("tilted"), "ok": p.get("ok", False),
                       "err": p.get("err"), "noface": p.get("noface"), "manual": p.get("manual", []),
                       "faces": [{"box": [round(v, 4) for v in f["box"]], "label": f["label"], "sure": f["sure"],
                                  "subject": f.get("subject", False), "closed": f.get("closed", False),
                                  "note": f.get("cloth_note")}
                                 for f in p["faces"]]} for p in self.photos]
            return {"folder": self.folder, "klass": self.klass, "clusters": clusters, "photos": photos,
                    "sid": os.path.basename(self.dir) + "-" + str(len(self.photos)),
                    "amb": counts.get(AMB, 0),
                    "groups": self.groups}

    # ------------------------------------------------ 사용자 조작
    def op(self, o):
        with self.lock:
            t = o["type"]
            if t == "set_status":       # best / check / out
                for pid in o["ids"]:
                    self.photos[pid]["status"] = o["status"]
            elif t == "set_best":       # 비슷한 컷 중 이 사진을 베스트로
                p = self.photos[o["id"]]
                for i in self.groups[p["group"]]:
                    if self.photos[i]["status"] in ("best", "check", "dup"):
                        self.photos[i]["status"] = "dup"
                p["status"] = "best"
            elif t in ("move_faces", "assign_photos"):
                target = o.get("target")
                if target == "new":
                    nm = (o.get("new_name") or "").strip() or None
                    exist = next((k for k, c in self.clusters.items() if nm and c["name"] == nm), None)
                    if exist:
                        target = exist
                    else:
                        n = 1 + max([int(k[2:]) for k in self.clusters if k.startswith("c:")] or [0])
                        target = "c:%d" % n
                        self.clusters[target] = {"name": nm, "ignored": False, "known": False}
                if t == "move_faces":   # [[pid, fi, 원래묶음], ...]  fi == -1 이면 직접 넣은 사진
                    for item in o["faces"]:
                        pid, fi = item[0], item[1]
                        p = self.photos[pid]
                        if fi == -1:
                            src = item[2] if len(item) > 2 else None
                            if src in p["manual"]:
                                p["manual"].remove(src)
                            if target and target != AMB and target not in p["manual"]:
                                p["manual"].append(target)
                            continue
                        f = p["faces"][fi]
                        f["label"], f["sure"], f["cloth_note"] = target, True, None
                else:   # 사진 정리 목록에서 아이에게 넣기
                    for pid in o["ids"]:
                        p = self.photos[pid]
                        if p["status"] not in ("best", "check"):
                            p["status"] = "best"   # 빠졌던 사진도 아이에게 넣으면 내보내기에 포함
                        free = [f for f in p["faces"] if f.get("subject") and f["label"] in (None, AMB)]
                        if free:
                            f = max(free, key=lambda f: f["px"])
                            f["label"], f["sure"], f["cloth_note"] = target, True, None
                        elif target not in p["manual"] and not any(f["label"] == target for f in p["faces"]):
                            p["manual"].append(target)
            elif t == "confirm":
                for pid, fi in o["faces"]:
                    f = self.photos[pid]["faces"][fi]
                    f["sure"], f["cloth_note"] = True, None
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
            if t in ("rename", "merge", "move_faces", "assign_photos", "ignore", "set_best", "set_status"):
                try:
                    self.sync_roster()
                except Exception as e:
                    log_error("명단 저장 실패: %r" % e)

    def sync_roster(self):
        """이름 붙은 아이 얼굴을 반 명단에 바로 저장 (내보내기 안 해도 다른 폴더에서 알아봄)"""
        base = getattr(self, "_roster_base", {})
        avatars = getattr(self, "_avatars", {})
        written = getattr(self, "_written", set())
        kept = [p for p in self.photos if p["status"] in ("best", "check")]
        roster = Roster(self.klass)
        now = {}
        for k, c in self.clusters.items():
            if k == AMB or c.get("ignored") or not c.get("name"):
                continue
            fs = [(p, f) for p in kept for f in p["faces"]
                  if f["label"] == k and f["emb"] is not None and f.get("subject") and f.get("how") != "cloth"]
            if fs:
                now.setdefault(c["name"], []).extend(fs)
        for name, fs in now.items():
            fs.sort(key=lambda pf: -pf[1]["px"])
            step = max(1, len(fs) // 20)
            embs = [f["emb"] for _, f in fs[::step][:20]]
            if not avatars.get(name):
                avatars[name] = face_jpeg_b64(fs[0][0], fs[0][1], 96)
            roster.people[name] = {"embs": (base.get(name, []) + embs)[-ROSTER_MAX_PER_PERSON:],
                                   "avatar": avatars.get(name), "updated": time.strftime("%Y-%m-%d")}
            written.add(name)
        for name in list(written):   # 이번에 붙였다가 지운·바꾼 이름은 명단에서도 정리
            if name not in now:
                if name in base:
                    roster.people[name] = {"embs": base[name], "avatar": avatars.get(name),
                                           "updated": roster.people.get(name, {}).get("updated")}
                else:
                    roster.people.pop(name, None)
                written.discard(name)
        self._avatars, self._written = avatars, written
        roster.save()

    def _merge(self, src, dst):
        for p in self.photos:
            if src in p.get("manual", []):
                p["manual"] = [dst if k == src else k for k in p["manual"]]
                p["manual"] = list(dict.fromkeys(p["manual"]))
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
            names = {k: _safe(c["name"]) for k, c in self.clusters.items()
                     if not c["ignored"] and c["name"] and k != AMB}
            anon = {}
            for p in kept:
                for f in p["faces"]:
                    k = f["label"]
                    if k and k != AMB and k not in names and k in self.clusters and not self.clusters[k]["ignored"]:
                        anon.setdefault(k, "이름 미지정 %d" % (len(anon) + 1))
            folder_of = dict(names, **anon)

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

        links = copies = 0
        progress.update(phase="export", done=0, total=len(kept), msg="내보내는 중")
        for i, p in enumerate(kept):
            labs = [f["label"] for f in p["faces"] if f["label"] in folder_of] + \
                   [k for k in p.get("manual", []) if k in folder_of]
            targets = [os.path.join(out_dir, folder_of[k]) for k in dict.fromkeys(labs)]
            if not targets:
                pending = any(f.get("subject") and f["label"] in (None, AMB) for f in p["faces"])
                targets = [os.path.join(out_dir, "분류 안 됨" if pending else "아이 없음")]
            first = None
            for td in targets:
                os.makedirs(td, exist_ok=True)
                dst = os.path.join(td, uniq(td, os.path.basename(p["rel"])))
                if os.path.exists(dst):
                    continue
                if first is None:   # 첫 폴더에만 실제 복사 (원본은 그대로)
                    shutil.copy2(p["path"], dst)
                    copies += 1
                    first = dst
                    continue
                try:
                    os.link(first, dst)   # 나머지 아이 폴더는 하드링크: 용량 추가 없음
                    links += 1
                except OSError:
                    shutil.copy2(first, dst)
                    copies += 1
            progress["done"] = i + 1

        # 명단 업데이트: 이름 붙은 아이의 주인공 얼굴을 기억
        with self.lock:
            self.sync_roster()
            for k in list(names):   # 이름 붙은 묶음은 이제 명단 인물로 전환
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
