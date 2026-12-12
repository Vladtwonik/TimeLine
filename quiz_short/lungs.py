"""Шаблон «Сколько лет твоим лёгким? Задержи дыхание» (1080x1920, 30 fps).

Usage: STYLE=ocean MUSIC_DIR=... python3 lungs.py ASSETS_DIR TTS_DIR OUT.mp4
TTS_DIR: l0..l7.wav (22050 Гц) + words.json — тексты в LINES.
Свои персонажи: положи PNG с прозрачным фоном в CHARS_DIR/1.png..5.png (сверху вниз), иначе рисуются встроенные лёгкие.
"""
import sys, os, math, random, wave, subprocess, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import art, styles, common
from common import make_glossy, ease_back, paste_center

ASSETS, TTS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
W, H, FPS, SR = 1080, 1920, 30, 22050
random.seed(4); np.random.seed(4)
_st = os.environ.get("STYLE", "ocean")
STYLE = styles.PRESETS[_st] if _st in styles.PRESETS else json.load(open(_st))
MUSIC_DIR = os.environ.get("MUSIC_DIR", "")
CHARS_DIR = os.environ.get("CHARS_DIR", "")
PREVIEW = [float(x) for x in os.environ.get("PREVIEW", "").split(",") if x]

LINES = [
    "Задержи дыхание и узнай, сколько лет твоим лёгким!",
    "Вдохни поглубже и не дыши!",
    "268 лет!", "78 лет!", "37 лет!", "14 лет! Ещё чуть-чуть!", "1 год! Ты легенда!",
    "Пиши в комментариях, до какого уровня дошёл!",
]
AGES = ["268 ЛЕТ", "78 ЛЕТ", "37 ЛЕТ", "14 ЛЕТ", "1 ГОД"]
ACOL = [(255, 70, 70), (255, 140, 40), (255, 210, 50), (150, 230, 60), (60, 225, 130)]
HL = [(120, 255, 120), (255, 225, 60), (90, 220, 255), (255, 120, 200)]


def font(name, size, weight=None):
    f = ImageFont.truetype(f"{ASSETS}/{name}", size)
    if weight: f.set_variation_by_axes([weight])
    return f

F_HEAD = font("RussoOne.ttf", 104)
F_SUB = font("Montserrat.ttf", 80, 900)
F_AGE = font("Montserrat.ttf", 92, 900)
F_TIME = font("Montserrat.ttf", 60, 900)

# ---------- аудио и таймлайн ----------
def load_wav(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768

voices = [load_wav(f"{TTS}/l{i}.wav") for i in range(8)]
vd = [len(v) / SR for v in voices]
vs = [0.15]
vs.append(vs[0] + vd[0] + 0.1)
HOLD0 = vs[1] + vd[1] + 0.1           # старт задержки дыхания
node_t = [HOLD0 + 1.0]                  # моменты, когда шарик доходит до уровня
for i in range(1, 5):
    node_t.append(node_t[-1] + max(vd[i + 1] + 0.35, 1.7))
for i in range(5):
    vs.append(node_t[i] + 0.05)
vs.append(vs[6] + vd[6] + 0.3)
END = vs[7] + vd[7] + 0.5
NF = int(END * FPS)
print("duration", round(END, 2))

n = int(END * SR) + SR
vtrack = np.zeros(n, np.float32)
for st, v in zip(vs, voices):
    i0 = int(st * SR); vtrack[i0:i0 + len(v)] += v
env = np.convolve(np.abs(vtrack), np.ones(SR // 30) / (SR // 30), "same"); env /= env.max() + 1e-6

def tone(f, d, decay=8.0, amp=0.5):
    tt = np.arange(int(d * SR)) / SR
    return amp * np.sin(2 * np.pi * f * tt) * np.exp(-decay * tt)
sfx = np.zeros(n, np.float32)
def put(sig, at, g=1.0):
    i0 = int(at * SR)
    if i0 < n: sfx[i0:i0 + len(sig)] += g * sig[: n - i0]
nz = np.random.randn(int(0.3 * SR)).astype(np.float32)
whoosh = np.convolve(nz, np.ones(30) / 30, "same") * np.hanning(len(nz))
tt = np.arange(int(0.12 * SR)) / SR
pop = 0.5 * np.sin(2 * np.pi * (700 - 3000 * tt) * tt) * np.exp(-25 * tt)
def ding(f0):
    out = np.zeros(int(0.7 * SR), np.float32)
    for m, a in ((1, 0.45), (1.5, 0.25), (2, 0.12)):
        x = tone(f0 * m, 0.7, 5, a); out[:len(x)] += x
    return out
put(whoosh, 0.0, 0.3)
for i in range(5):
    put(pop, 0.5 + i * 0.12, 0.2)
put(whoosh, HOLD0, 0.6)
for s in np.arange(HOLD0 + 1, node_t[-1] + 0.5, 1.0):  # тиканье секунд
    put(tone(1500, 0.05, 60, 0.4), s, 0.7)
for i, t_ in enumerate(node_t):
    put(ding(880 * 2 ** (i * 2 / 12)), t_, 0.9)
put(pop, vs[7], 0.8)

mus = np.zeros(n, np.float32)
_mf = f"{MUSIC_DIR}/{STYLE.get('music')}.wav" if MUSIC_DIR else ""
if _mf and os.path.exists(_mf):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-stream_loop", "-1", "-i", _mf, "-t", str(n / SR), "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"], capture_output=True).stdout
    m_ = np.frombuffer(raw, np.float32); mus[:len(m_)] = m_[:n]
    mus = mus / (np.sqrt(np.mean(mus ** 2)) + 1e-6) * 0.075
    fo = int(0.6 * SR); e_ = int(END * SR); mus[e_ - fo:e_] *= np.linspace(1, 0, fo)
duck = 1 - 0.6 * np.clip(np.convolve(np.abs(vtrack) > 0.02, np.ones(SR // 5) / (SR // 5), "same"), 0, 1)
mix = (vtrack + sfx * 0.5 + mus * duck)[: int(END * SR)]
mix /= max(1.0, np.abs(mix).max() / 0.95)
AUDIO = f"{OUT}.audio.wav"
with wave.open(AUDIO, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())

# субтитры
WORDS = json.load(open(f"{TTS}/words.json")) if os.path.exists(f"{TTS}/words.json") else {}
SUBS = []
for li, (st, dur) in enumerate(zip(vs, vd)):
    words = LINES[li].upper().replace("!", "").replace(".", "").replace(",", "").split()
    wj = WORDS.get(str(li))
    if wj and len(wj) == len(words):
        for wi, (w, (_, a, b)) in enumerate(zip(words, wj)):
            SUBS.append(dict(line=li, i=wi, w=w, s=st + a, e=st + b))
        continue
    wts = [len(w) + 2.5 for w in words]; tot = sum(wts); acc = st + 0.08
    for wi, (w, wt) in enumerate(zip(words, wts)):
        d_ = (dur - 0.2) * wt / tot
        SUBS.append(dict(line=li, i=wi, w=w, s=acc, e=acc + d_)); acc += d_
SUBR = common.Subs(SUBS, F_SUB, HL, y=1335)

# ---------- графика ----------
BGR = styles.Background(STYLE, f"{ASSETS}/Montserrat.ttf")
HEAD = make_glossy("ПРОВЕРКА ЛЁГКИХ", F_HEAD, (90, 220, 255), depth=13, stroke=10)[0]
if HEAD.width > W - 50:
    HEAD = HEAD.resize((W - 50, int(HEAD.height * (W - 50) / HEAD.width)), Image.LANCZOS)
MASCOT = art.Mascot(**STYLE.get("mascot", {}))

ROW_Y = [445 + i * 190 for i in range(5)]
TRACK_X = 470
CH_X = 250


def portrait(i):
    p = f"{CHARS_DIR}/{i + 1}.png" if CHARS_DIR else ""
    if p and os.path.exists(p):
        im = Image.open(p).convert("RGBA"); im.thumbnail((200, 200), Image.LANCZOS)
        return im
    return art.make_lungs(art.LUNG_KINDS[i], 225)

CH = [portrait(i) for i in range(5)]
CH_GREY = [art.grey(c, 0.75) for c in CH]
AGE_ON = [make_glossy(a, F_AGE, c, depth=10, stroke=9)[0] for a, c in zip(AGES, ACOL)]
AGE_OFF = [art.grey(a, 0.8) for a in AGE_ON]


def make_node(locked):
    S = 4; r = 46
    im = Image.new("RGBA", (120 * S, 120 * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = 60 * S
    d.ellipse((c - (r + 8) * S, c - (r + 8) * S, c + (r + 8) * S, c + (r + 8) * S), fill=(25, 10, 40))
    col_t, col_b = ((150, 150, 165), (90, 90, 105)) if locked else ((255, 235, 120), (240, 160, 20))
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).ellipse((c - r * S, c - r * S, c + r * S, c + r * S), fill=255)
    art._fill(im, m, col_t, col_b, (60 - r) / 120, (60 + r) / 120)
    d = ImageDraw.Draw(im)
    if locked:  # замочек
        d.arc((c - 16 * S, c - 34 * S, c + 16 * S, c + 2 * S), 180, 360, fill=(40, 30, 50), width=7 * S)
        d.rounded_rectangle((c - 24 * S, c - 14 * S, c + 24 * S, c + 22 * S), 7 * S, fill=(255, 200, 40), outline=(40, 30, 50), width=4 * S)
        d.ellipse((c - 5 * S, c - 2 * S, c + 5 * S, c + 8 * S), fill=(40, 30, 50))
    else:  # галочка
        d.line((c - 22 * S, c + 2 * S, c - 6 * S, c + 18 * S, c + 24 * S, c - 16 * S), fill=(255, 255, 255), width=11 * S, joint="curve")
    g = Image.new("L", im.size, 0); ImageDraw.Draw(g).ellipse((c - 30 * S, c - 38 * S, c + 6 * S, c - 18 * S), fill=150)
    im.alpha_composite(Image.merge("RGBA", [Image.new("L", im.size, 255)] * 3 + [g.filter(ImageFilter.GaussianBlur(3 * S))]))
    return im.resize((120, 120), Image.LANCZOS)

NODE_L, NODE_U = make_node(True), make_node(False)


def make_ball():
    S = 4; im = Image.new("RGBA", (90 * S, 90 * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = 45 * S
    d.ellipse((c - 40 * S, c - 40 * S, c + 40 * S, c + 40 * S), fill=(25, 10, 40))
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).ellipse((c - 34 * S, c - 34 * S, c + 34 * S, c + 34 * S), fill=255)
    art._fill(im, m, (150, 255, 255), (20, 160, 230), 0.1, 0.9)
    g = Image.new("L", im.size, 0); ImageDraw.Draw(g).ellipse((c - 22 * S, c - 28 * S, c + 2 * S, c - 10 * S), fill=200)
    im.alpha_composite(Image.merge("RGBA", [Image.new("L", im.size, 255)] * 3 + [g.filter(ImageFilter.GaussianBlur(2 * S))]))
    return im.resize((90, 90), Image.LANCZOS)

BALL = make_ball()
BUBBLE = Image.new("RGBA", (300, 250), (0, 0, 0, 0))
_d = ImageDraw.Draw(BUBBLE)
_d.ellipse((10, 10, 290, 200), fill=(255, 80, 150)); _d.polygon([(70, 170), (40, 245), (130, 190)], fill=(255, 80, 150))
for _i in range(3):
    _x = 90 + _i * 60; _d.ellipse((_x - 20, 85, _x + 20, 125), fill=(255, 255, 255))


def smooth(x):
    x = min(max(x, 0), 1); return x * x * (3 - 2 * x)


def ball_y(t):
    y_start = ROW_Y[0] - 110
    if t < HOLD0: return y_start
    if t < node_t[0]: return y_start + (ROW_Y[0] - y_start) * smooth((t - HOLD0) / (node_t[0] - HOLD0))
    for i in range(4):
        if t < node_t[i + 1]:
            return ROW_Y[i] + (ROW_Y[i + 1] - ROW_Y[i]) * smooth((t - node_t[i]) / (node_t[i + 1] - node_t[i]))
    return ROW_Y[4]


PARTS = []  # конфетти: (t0, x, y, vx, vy, col)
for i, t_ in enumerate(node_t):
    for _ in range(26):
        a = random.uniform(0, 2 * math.pi); sp = random.uniform(250, 650)
        PARTS.append((t_, TRACK_X, ROW_Y[i], sp * math.cos(a), sp * math.sin(a) - 250,
                      random.choice([(255, 220, 60), (90, 220, 255), (255, 110, 180), (120, 255, 140)])))


def draw_mascot(img, t):
    m = float(env[min(int(t * SR), len(env) - 1)])
    mouth = min(1.0, m * 2.2) if m > 0.06 else 0.0
    blink = 1.0 if any(b <= t < b + 0.16 for b in (1.4, 5.2, 9.3, 13.1, 17.6)) else 0.0
    lay = MASCOT.frame(mouth, blink)
    sq = 0.025 * math.sin(t * 2 * math.pi * 1.1) + 0.05 * mouth
    if HOLD0 <= t < node_t[-1] and mouth == 0:  # «надувается», пока держит дыхание
        sq += 0.04 * (0.5 + 0.5 * math.sin(t * 4))
    sc = 0.66
    L = lay.resize((int(lay.width * sc * (1 - sq * 0.6)), int(lay.height * sc * (1 + sq))), Image.BILINEAR)
    L = L.rotate(math.sin(t * 1.7) * 3.5, resample=Image.BICUBIC, center=(L.width / 2, L.height * 0.9))
    img.alpha_composite(L, (int(W - 250 - L.width / 2), int(1880 - L.height * (575 / 660))))


def frame(t):
    img = BGR.frame(t)
    paste_center(img, HEAD, W / 2, 115, ease_back(t / 0.4))
    d = ImageDraw.Draw(img)
    # трубка-трек
    y0, y1 = ROW_Y[0] - 110, ROW_Y[4]
    d.rounded_rectangle((TRACK_X - 34, y0 - 34, TRACK_X + 34, y1 + 34), 34, fill=(25, 10, 40))
    d.rounded_rectangle((TRACK_X - 26, y0 - 26, TRACK_X + 26, y1 + 26), 26, fill=(60, 50, 90))
    by = ball_y(t)
    if by > y0:
        d.rounded_rectangle((TRACK_X - 20, y0 - 20, TRACK_X + 20, by), 20, fill=(70, 220, 160))
    d.rounded_rectangle((TRACK_X - 18, y0 - 14, TRACK_X - 8, y1 + 10), 5, fill=(255, 255, 255, 70))
    for i in range(5):
        k = ease_back((t - 0.45 - i * 0.12) / 0.4)
        if k <= 0: continue
        y = ROW_Y[i]
        on = t >= node_t[i]
        pk = 1 + 0.25 * max(0, 1 - (t - node_t[i]) / 0.35) if on else 1.0
        bob = math.sin(t * 5 + i) * 5 if on else 0
        paste_center(img, (CH if on else CH_GREY)[i], CH_X - (1 - k) * 500, y + bob, k * pk)
        paste_center(img, NODE_U if on else NODE_L, TRACK_X, y, k * (1.15 if on and t - node_t[i] < 0.3 else 1))
        lay = AGE_ON[i] if on else AGE_OFF[i]
        paste_center(img, lay, 545 + lay.width / 2 * 0.82 + (1 - k) * 600, y, k * 0.82 * pk)
    if t >= HOLD0:
        paste_center(img, BALL, TRACK_X, by, 1 + 0.06 * math.sin(t * 12))
    # секундомер
    if HOLD0 <= t:
        sec = min(t, node_t[-1]) - HOLD0
        lay = make_glossy(f"{sec:4.1f} СЕК", F_TIME, (255, 255, 255), depth=7, stroke=7)[0]
        paste_center(img, lay, W / 2, 262, ease_back((t - HOLD0) / 0.3))
    # конфетти
    for (t0, x, y, vx, vy, col) in PARTS:
        dt = t - t0
        if 0 <= dt < 1.1:
            px, py = x + vx * dt, y + vy * dt + 900 * dt * dt
            r = 9 * (1 - dt / 1.1) + 2
            d.rectangle((px - r, py - r * 0.6, px + r, py + r * 0.6), fill=col)
    if t >= vs[7]:
        paste_center(img, BUBBLE, 260, 1640, ease_back((t - vs[7]) / 0.3) * (1 + 0.04 * math.sin(t * 10)))
    SUBR.draw(img, t)
    draw_mascot(img, t)
    return img


if PREVIEW:
    for x in PREVIEW:
        frame(x).convert("RGB").save(f"{OUT}_{x:.1f}.png")
    sys.exit()
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                       "-i", AUDIO, "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-shortest", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for fi in range(NF):
    ff.stdin.write(frame(fi / FPS).convert("RGB").tobytes())
ff.stdin.close(); ff.wait(); os.remove(AUDIO)
print("done", OUT, NF, "frames")
