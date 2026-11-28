"""
Animated style for Mannda Kathe: free AI paintings + "2.5D" motion.

  paint()   one picture per shot from its "prompt"
            1. Pollinations.ai (free, no key)   2. Hugging Face FLUX.1-schnell (HF_TOKEN)   else None
  depth()   Depth Anything V2 Small (free, CPU) so near things move more than far things
  animate() camera move + parallax + effects, written straight to an MP4

Effects ("fx" in a shot): night, fire, embers, smoke, water, sun, lamp, motes, shake
Moves ("move"):          in, out, left, right, up, down
"""
import math, os, subprocess, time, urllib.parse
import numpy as np

W, H, FPS = 1080, 1920, 30
UA = {"User-Agent": "ManndaKatheBot/1.0 (Tulu heritage shorts)"}


def log(*a):
    print("[animate]", *a, flush=True)


# ---------------------------------------------------------------- pictures
def build_prompt(topic, shot):
    parts = [topic.get("art", "warm painted 2D illustration"), shot["prompt"]]
    if shot.get("hero") and topic.get("character"):
        parts.append("The queen Abbakka: " + topic["character"])
    parts.append("vertical portrait composition, cinematic lighting, highly detailed painting, "
                 "no text, no letters, no captions, no watermark, no logo")
    return ". ".join(p.strip().rstrip(".") for p in parts)


def _is_image(data):
    from PIL import Image
    import io
    try:
        im = Image.open(io.BytesIO(data)); im.load()
        return min(im.size) >= 400
    except Exception:
        return False


def paint(prompt, seed, path):
    """Returns the source name ('Pollinations' / 'Hugging Face') or None."""
    import requests
    url = ("https://image.pollinations.ai/prompt/" + urllib.parse.quote(prompt[:1500]) +
           f"?width=768&height=1344&seed={seed}&model=flux&nologo=true&private=true&referrer=manndakathe")
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=240)
            if r.ok and _is_image(r.content):
                path.write_bytes(r.content); return "Pollinations"
            log(f"pollinations try {attempt + 1}: HTTP {r.status_code}")
        except Exception as e:
            log(f"pollinations try {attempt + 1}: {e}")
        time.sleep(15 * (attempt + 1))
    tok = os.getenv("HF_TOKEN")
    if tok:
        for attempt in range(2):
            try:
                r = requests.post("https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
                                  headers={"Authorization": f"Bearer {tok}", **UA}, timeout=240,
                                  json={"inputs": prompt[:1500], "parameters": {"width": 768, "height": 1344, "seed": seed}})
                if r.ok and _is_image(r.content):
                    path.write_bytes(r.content); return "Hugging Face"
                log(f"hugging face try {attempt + 1}: HTTP {r.status_code} {r.text[:200]}")
            except Exception as e:
                log(f"hugging face try {attempt + 1}: {e}")
            time.sleep(10)
    return None


def cover(path, w=W, h=H, margin=1.18):
    """Load an image and resize/crop it to cover w*margin x h*margin (room for camera moves)."""
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    tw, th = int(w * margin), int(h * margin)
    s = max(tw / im.shape[1], th / im.shape[0])
    im = cv2.resize(im, (math.ceil(im.shape[1] * s), math.ceil(im.shape[0] * s)), interpolation=cv2.INTER_LANCZOS4)
    y, x = (im.shape[0] - th) // 2, (im.shape[1] - tw) // 2
    return np.ascontiguousarray(im[y:y + th, x:x + tw])


# ---------------------------------------------------------------- depth
_depth_pipe = None


def depth(img_bgr, test=False):
    """0 = far, 1 = near, smoothed, same size as img."""
    import cv2
    h, w = img_bgr.shape[:2]
    d = None
    if not test:
        global _depth_pipe
        try:
            if _depth_pipe is None:
                from transformers import pipeline
                _depth_pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device="cpu")
            from PIL import Image
            small = cv2.resize(img_bgr, (w // 2, h // 2))
            out = _depth_pipe(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            d = np.asarray(out["predicted_depth"].squeeze().float().numpy(), dtype=np.float32)
        except Exception as e:
            log("depth model unavailable, using a simple gradient:", e)
    if d is None:   # lower part of a picture is usually nearer
        d = np.tile(np.linspace(0, 1, h, dtype=np.float32)[:, None], (1, w)) ** 1.5
    d = cv2.resize(d, (w, h))
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.GaussianBlur(d, (0, 0), sigmaX=w / 90)


# ---------------------------------------------------------------- effects
class Particles:
    def __init__(self, n, rng, kind):
        self.kind, self.rng = kind, rng
        self.p = rng.random((n, 2)) * [W, H]
        self.v = rng.normal(size=(n, 2)) * [6, 4]
        self.size = rng.uniform(1.5, 4.5 if kind == "embers" else 3.0, n)
        self.phase = rng.random(n) * 6.28

    def step(self, layer, t):
        import cv2
        dt = 1 / FPS
        if self.kind == "embers":
            self.v[:, 1] -= 40 * dt
            self.v[:, 0] += self.rng.normal(size=len(self.v)) * 8 * dt
            self.v[:, 1] = np.clip(self.v[:, 1], -220, 0)
        else:  # motes: slow drift
            self.v[:, 0] = 12 * np.sin(t * 0.6 + self.phase)
            self.v[:, 1] = -8 + 6 * np.cos(t * 0.4 + self.phase)
        self.p += self.v * dt
        dead = (self.p[:, 1] < -20) | (self.p[:, 0] < -20) | (self.p[:, 0] > W + 20)
        if dead.any():
            k = int(dead.sum())
            self.p[dead] = np.c_[self.rng.random(k) * W, H + self.rng.random(k) * 60 if self.kind == "embers"
                                 else self.rng.random(k) * H]
            self.v[dead] = 0
        col = (40, 140, 255) if self.kind == "embers" else (170, 220, 255)
        for (x, y), s, ph in zip(self.p, self.size, self.phase):
            a = 0.55 + 0.45 * math.sin(t * 5 + ph)
            cv2.circle(layer, (int(x) // 2, int(y) // 2), max(1, int(s * a)), col, -1, cv2.LINE_AA)


def _noise(rng, w, h, scale):
    import cv2
    n = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), scale / 3)


def animate(img, dep, seconds, move, fx, seed, dst, fade_in=0.25):
    """Render one shot to dst (mp4, no audio)."""
    import cv2
    rng = np.random.default_rng(seed)
    fx = set(fx or [])
    n = max(1, int(round(seconds * FPS)))
    sh, sw = img.shape[:2]
    U, V = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cu, cv_ = (U - W / 2), (V - H / 2)
    mx, my = (sw - W) / 2, (sh - H) / 2          # free border for pans
    vig = (1 - 0.35 * ((cu / (W * 0.75)) ** 2 + (cv_ / (H * 0.75)) ** 2)).clip(0.45, 1)[..., None].astype(np.float32)
    lower = np.clip((V - H * 0.55) / (H * 0.45), 0, 1)
    glow = (np.clip((V - H * 0.35) / (H * 0.65), 0, 1) ** 2)[..., None].astype(np.float32)
    sunmask = np.exp(-((U - W * 0.7) ** 2 + (V - H * 0.18) ** 2) / (2 * (W * 0.45) ** 2))[..., None].astype(np.float32)
    smoke = _noise(rng, W, H * 2, 160) if "smoke" in fx else None
    parts = []
    if "embers" in fx: parts.append(Particles(70, rng, "embers"))
    if "motes" in fx: parts.append(Particles(45, rng, "motes"))
    shake = None
    if "shake" in fx:   # smooth hand-held jitter of a few pixels
        shake = cv2.GaussianBlur((rng.normal(size=(n + 8, 2)) * 14).astype(np.float32), (1, 7), 0)

    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                           "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    for f in range(n):
        t = f / max(n - 1, 1)
        e = 0.5 - 0.5 * math.cos(math.pi * t)              # ease in-out
        z, px, py, par = 1.0, 0.0, 0.0, 0.0
        if move == "in":    z = 1.0 + 0.12 * e
        elif move == "out": z = 1.12 - 0.12 * e
        elif move == "left":  px, z = mx * 0.85 * (1 - 2 * e), 1.03
        elif move == "right": px, z = -mx * 0.85 * (1 - 2 * e), 1.03
        elif move == "up":    py, z = my * 0.85 * (1 - 2 * e), 1.03
        elif move == "down":  py, z = -my * 0.85 * (1 - 2 * e), 1.03
        else: z = 1.0 + 0.05 * e
        if shake is not None:
            px += shake[f, 0]; py += shake[f, 1]
        # camera map (output -> source), then parallax: near pixels move/zoom more
        bx = (sw / 2 + px) + cu / z
        by = (sh / 2 + py) + cv_ / z
        dd = cv2.remap(dep, bx, by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        k = (e - 0.5)
        if move in ("in", "out"):
            zz = 1 + 0.07 * dd * (k if move == "in" else -k)
            mapx, mapy = (sw / 2 + px) + cu / (z * zz), (sh / 2 + py) + cv_ / (z * zz)
        else:
            dirx = {"left": 1, "right": -1}.get(move, 0); diry = {"up": 1, "down": -1}.get(move, 0)
            mapx, mapy = bx + dirx * 70 * k * (dd - 0.5), by + diry * 70 * k * (dd - 0.5)
        if "water" in fx:
            mapx = mapx + (np.sin(V * 0.045 + f * 0.18) * 2.2 * lower).astype(np.float32)
        frame = cv2.remap(img, mapx.astype(np.float32), mapy.astype(np.float32), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        ts = f / FPS
        if "night" in fx:
            frame = frame * np.float32([1.05, 0.82, 0.7]) * 0.85
        if "fire" in fx:
            fl = 0.55 + 0.25 * math.sin(ts * 9.1) + 0.2 * math.sin(ts * 23.7 + 1.3)
            frame += glow * np.float32([10, 60, 150]) * fl
        if "lamp" in fx:
            fl = 0.93 + 0.05 * math.sin(ts * 7.3) + 0.03 * math.sin(ts * 17.9)
            frame = frame * fl + vig * np.float32([4, 18, 40]) * (fl - 0.88) * 4
        if "sun" in fx:
            frame += sunmask * np.float32([40, 110, 170]) * (0.6 + 0.15 * math.sin(ts * 0.9))
        if smoke is not None:
            off = int((ts * 40) % H)
            s = smoke[off:off + H][..., None] * 0.28
            frame = frame * (1 - s) + 175 * s
        if parts:
            layer = np.zeros((H // 2, W // 2, 3), np.uint8)
            for p in parts: p.step(layer, ts)
            layer = cv2.resize(cv2.GaussianBlur(layer, (0, 0), 1.6), (W, H)).astype(np.float32)
            frame += layer * 1.4
        frame *= vig
        if fade_in and ts < fade_in:
            frame *= ts / fade_in
        ff.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed while writing " + str(dst))


def test_painting(k, path):
    """Offline placeholder: a simple painted-looking scene."""
    import cv2
    rng = np.random.default_rng(k)
    img = np.zeros((1344, 768, 3), np.uint8)
    for y in range(1344):
        c = y / 1344
        img[y] = (int(120 + 100 * c), int(80 + 60 * c), int(40 + 30 * (1 - c)))
    cv2.circle(img, (520, 260), 90, (120, 210, 255), -1)
    for i in range(6):
        x = int(rng.integers(0, 768)); cv2.ellipse(img, (x, 1100), (180, 260), 0, 180, 360, (40, 90, 60), -1)
    cv2.rectangle(img, (330, 700), (430, 1250), (30, 40, 90), -1)
    cv2.imwrite(str(path), img)
    return "test"
