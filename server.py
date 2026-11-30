"""OCR service. Plain HTTP, no vendor APIs. Tesseract (Apache 2.0) with Hebrew + English.

POST /ocr   body = raw file bytes (image/* or application/pdf), header Authorization: Bearer $OCR_SERVICE_TOKEN
            optional query: ?lang=heb+eng
            -> {"text": str, "confidence": 0..100, "pages": n, "page_confidence": [..], "engine": "tesseract x.y"}
GET  /health -> {"ok": true}
"""
import io, json, os, subprocess, sys, tempfile, hmac, glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image, ImageOps

TOKEN = os.environ.get("OCR_SERVICE_TOKEN", "")
MAX_BYTES = int(os.environ.get("OCR_MAX_BYTES", str(15 * 1024 * 1024)))
MAX_PAGES = int(os.environ.get("OCR_MAX_PAGES", "8"))
_TD = os.environ.get("TESSDATA_PREFIX", "/opt/tessdata")
# heb_rivok (Apache-2.0, Rivok/tesseract-heb-rivok) reads Hebrew better than the stock model; the stock one is the fallback.
LANG = os.environ.get("OCR_LANG") or ("heb_rivok+eng" if os.path.exists(os.path.join(_TD, "heb_rivok.traineddata")) else "heb+eng")
TARGET_LONG_SIDE = int(os.environ.get("OCR_LONG_SIDE", "1300"))  # about 200 dpi on A4; lower is faster on small CPUs
Image.MAX_IMAGE_PIXELS = 120_000_000
import time as _time
BUDGET = float(os.environ.get("OCR_BUDGET_S", "80"))   # hard per-request budget once reading starts
QUEUE_WAIT = float(os.environ.get("OCR_QUEUE_WAIT_S", "25"))  # a request that waits longer is refused (503) instead of piling up
_deadline = [0.0]
def _left() -> float:
    return _deadline[0] - _time.time()
_lock = __import__("threading").Semaphore(int(os.environ.get("OCR_CONCURRENCY", "1")))


def tess_version():
    try:
        return subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:
        return "tesseract"


def deskew(img: Image.Image) -> Image.Image:
    """Projection-profile deskew for small angles (up to 8 degrees)."""
    small = img.copy(); small.thumbnail((900, 900))
    a = np.asarray(small.convert("L"), dtype=np.uint8)
    bw = (a < a.mean() * 0.85).astype(np.uint8)
    if bw.sum() < 200:
        return img
    best, best_s = 0.0, -1.0
    bwi = Image.fromarray(bw * 255)
    for ang in np.arange(-8, 8.1, 0.5):
        r = np.asarray(bwi.rotate(float(ang), resample=Image.NEAREST, fillcolor=0)) > 0
        s = float(np.var(r.sum(axis=1)))
        if s > best_s:
            best, best_s = float(ang), s
    if abs(best) < 0.4:
        return img
    return img.rotate(best, resample=Image.BICUBIC, expand=True, fillcolor=255 if img.mode == "L" else (255, 255, 255))


def orient(path: str) -> int:
    """Tesseract OSD: returns degrees to rotate clockwise (0 if unsure)."""
    p = subprocess.run(["tesseract", path, "-", "--psm", "0", "-l", "osd"], capture_output=True, text=True, timeout=max(5.0, min(20.0, _left())))
    deg, conf = 0, 0.0
    for line in p.stdout.splitlines():
        if line.startswith("Rotate:"):
            deg = int(line.split(":")[1])
        if line.startswith("Orientation confidence:"):
            conf = float(line.split(":")[1])
    return deg if conf >= 2.0 else None


def trim_border(img: Image.Image) -> Image.Image:
    """Crop scanner or screenshot borders: keep the bounding box of the content with a small margin."""
    g = img.convert("L")
    a = np.asarray(g, dtype=np.uint8)
    bg = float(np.percentile(a, 90))
    mask = a < bg * 0.8
    if mask.sum() < 50:
        return img
    ys, xs = np.where(mask)
    h, w = a.shape
    # ignore thin stray lines at the very edge: require the box to be inside the image by at least 2 px or be the whole page
    m = 12
    box = (max(0, int(xs.min()) - m), max(0, int(ys.min()) - m), min(w, int(xs.max()) + m + 1), min(h, int(ys.max()) + m + 1))
    if (box[2] - box[0]) < w * 0.3 or (box[3] - box[1]) < h * 0.3:
        return img
    return img.crop(box)


def orient_by_reading(img: Image.Image, tmp: str) -> int:
    """Fallback when OSD is unsure: read 4 rotations of a small copy and keep the one with the most Hebrew/digit tokens."""
    import re as _re
    small = img.copy(); small.thumbnail((800, 800))
    best_deg, best_n = 0, -1
    for deg in (0, 90, 180, 270):
        if _left() < 12:
            break
        p = os.path.join(tmp, f"rot{deg}.png")
        small.rotate(-deg, expand=True, fillcolor=255).save(p)
        try:
            out = subprocess.run(["tesseract", p, "-", "-l", LANG, "--psm", "6"], capture_output=True, text=True, timeout=max(4.0, min(15.0, _left()))).stdout
        except subprocess.TimeoutExpired:
            continue
        n = len(_re.findall(r"[\u0590-\u05FF]{2,}|\d[\d,.]*\d", out))
        if n > best_n:
            best_deg, best_n = deg, n
    return best_deg


def prep(img: Image.Image) -> Image.Image:
    img = trim_border(ImageOps.exif_transpose(img).convert("L"))
    w, h = img.size
    scale = TARGET_LONG_SIDE / max(w, h)
    if scale < 0.6 or scale > 1.15:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=1)
    return img


def run_tess(path: str, psm: int):
    """Returns (text in logical reading order, mean word confidence) for one image file."""
    base = path + f".psm{psm}"
    try:
        subprocess.run(["tesseract", path, base, "-l", LANG, "--psm", str(psm), "-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=1"], capture_output=True, text=True, timeout=max(8.0, _left()))
    except subprocess.TimeoutExpired:
        return "", 0.0
    tsv = open(base + ".tsv", encoding="utf-8").read() if os.path.exists(base + ".tsv") else ""
    text = open(base + ".txt", encoding="utf-8").read() if os.path.exists(base + ".txt") else ""
    confs = []
    for row in tsv.splitlines()[1:]:
        c = row.split("\t")
        if len(c) >= 12 and c[11].strip() and float(c[10]) >= 0:
            confs.append(float(c[10]))
    return text.strip(), (sum(confs) / len(confs) if confs else 0.0)


ENGINE = os.environ.get("OCR_ENGINE", "tesseract")  # paddle = paddleocr-hebrew (ONNX, Apache-2.0); tesseract = fallback
MODELS = os.environ.get("OCR_MODELS_DIR", "/opt/rivok")
_PADDLE = None


def paddle_engine():
    global _PADDLE
    if _PADDLE is None:
        from paddleocr_hebrew import HebrewOCR
        _PADDLE = HebrewOCR.word(MODELS)
    return _PADDLE


def ocr_paddle(img: Image.Image, tmp: str, idx: int):
    """Rotate upright (Tesseract OSD), deskew, then read with paddleocr-hebrew. No per-word confidence is exposed, so a fixed middling value is returned and the product always asks for a check."""
    img = prep(img)
    path = os.path.join(tmp, f"p{idx}.png"); img.save(path)
    try:
        deg = orient(path)
    except Exception:
        deg = 0
    if deg:
        img = img.rotate(-deg, expand=True, fillcolor=255)
    img = deskew(img).convert("RGB")
    path2 = os.path.join(tmp, f"p{idx}b.png"); img.save(path2)
    r = paddle_engine().read(path2)
    lines = [l["text"] for l in r.get("lines", []) if l.get("text")]
    return "\n".join(lines).strip(), (70.0 if lines else 0.0)


def ocr_image(img: Image.Image, tmp: str, idx: int):
    if ENGINE == "paddle":
        try:
            return ocr_paddle(img, tmp, idx)
        except Exception as e:  # fall back to Tesseract so a model problem never loses the file
            print("paddle failed, using tesseract:", repr(e)[:200], file=sys.stderr)
    return ocr_image_tess(img, tmp, idx)


def ocr_image_tess(img: Image.Image, tmp: str, idx: int):
    """Orientation (fast OSD) and deskew first, then one psm 6 pass. A second layout pass only when time is left and confidence is low."""
    img = prep(img)
    path = os.path.join(tmp, f"p{idx}.png"); img.save(path)
    try:
        deg = orient(path)
    except Exception:
        deg = None
    if deg is None:
        deg = orient_by_reading(img, tmp)
    if deg:
        img = img.rotate(-deg, expand=True, fillcolor=255)
    img = deskew(img)
    path2 = os.path.join(tmp, f"p{idx}b.png"); img.save(path2)
    best = run_tess(path2, 6)
    if best[1] < 85 and _left() >= 28:
        r = run_tess(path2, 4)
        if r[1] > best[1]:
            best = r
    return best


def pdf_pages(data: bytes, tmp: str):
    src = os.path.join(tmp, "in.pdf"); open(src, "wb").write(data)
    subprocess.run(["pdftoppm", "-r", os.environ.get("OCR_PDF_DPI", "200"), "-l", str(MAX_PAGES), "-png", src, os.path.join(tmp, "pg")], check=True, timeout=120)
    for f in sorted(glob.glob(os.path.join(tmp, "pg*.png"))):
        yield Image.open(f)


def do_ocr(data: bytes):
    with tempfile.TemporaryDirectory() as tmp:
        imgs = list(pdf_pages(data, tmp)) if data[:5] == b"%PDF-" else [Image.open(io.BytesIO(data))]
        texts, confs = [], []
        for i, im in enumerate(imgs[:MAX_PAGES]):
            if i and _left() < 10:
                break
            t, c = ocr_image(im, tmp, i)
            texts.append(t); confs.append(round(c, 1))
        total = sum(len(t) for t in texts)
        conf = round(sum(c * max(1, len(t)) for c, t in zip(confs, texts)) / max(1, total), 1) if texts else 0.0
        return {"text": "\n\f".join(texts), "confidence": conf, "pages": len(texts), "page_confidence": confs, "engine": ("paddleocr-hebrew + " if ENGINE == "paddle" else "") + tess_version()}


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("content-type", "application/json; charset=utf-8"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            return self._send(200, {"ok": True, "engine": ("paddleocr-hebrew + " if ENGINE == "paddle" else "") + tess_version()})
        if urlparse(self.path).path == "/selftest":
            import time as t
            out = {}
            t0 = t.time()
            im = Image.new("L", (600, 120), 255)
            from PIL import ImageDraw
            ImageDraw.Draw(im).text((10, 40), "TEST 123 hello", fill=0)
            tmp = tempfile.mkdtemp(); p = os.path.join(tmp, "t.png"); im.save(p)
            out["prep_s"] = round(t.time() - t0, 2)
            for lang in ("eng", LANG):
                t1 = t.time()
                try:
                    subprocess.run(["tesseract", p, p + lang, "-l", lang, "--psm", "6"], capture_output=True, timeout=40)
                    out[lang + "_s"] = round(t.time() - t1, 2)
                except Exception as e:
                    out[lang + "_s"] = "fail " + repr(e)[:80]
            out["cpus"] = os.cpu_count(); out["lang"] = LANG
            return self._send(200, out)
        self._send(404, {"error": "not_found"})

    def do_POST(self):
        if urlparse(self.path).path != "/ocr":
            return self._send(404, {"error": "not_found"})
        auth = self.headers.get("authorization", "")
        if TOKEN and not hmac.compare_digest(auth, f"Bearer {TOKEN}"):
            return self._send(401, {"error": "unauthorized"})
        n = int(self.headers.get("content-length") or 0)
        if n <= 0 or n > MAX_BYTES:
            return self._send(413, {"error": "bad_size"})
        data = self.rfile.read(n)
        try:
            if not _lock.acquire(timeout=QUEUE_WAIT):
                return self._send(503, {"error": "busy"})
            try:
                _deadline[0] = _time.time() + BUDGET
                out = do_ocr(data)
            finally:
                _lock.release()
            self._send(200, out)
        except Exception as e:  # corrupt or unreadable input
            self._send(422, {"error": "unreadable", "detail": str(e)[:200]})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"ocr-service on :{port} ({tess_version()})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
