"""Рендер квиз-шортса в стиле «МОЗГО-ТЕСТ» (1080x1920, 30 fps, ~20 c).

Usage: python3 render.py ASSETS_DIR TTS_DIR OUT.mp4
ASSETS_DIR: RussoOne.ttf, Montserrat.ttf
TTS_DIR:    l0.wav .. l4.wav (piper, 22050 Hz) — тексты в LINES ниже.
"""
import sys, math, random, wave, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ASSETS, TTS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
W, H, FPS, SR = 1080, 1920, 30, 22050
random.seed(7); np.random.seed(7)

LINES = [
    "Только три процента пройдут этот тест!",
    "Первый уровень. Найди лишнюю букву.",
    "Сложный уровень. Найди число 69.",
    "Невозможный уровень! Какую цифру ты видишь?",
    "Пиши ответ в комментариях!",
]
LEVELS = [("1. ЛЁГКИЙ", (90, 230, 110)), ("2. СЛОЖНЫЙ", (255, 70, 80)), ("3. НЕВОЗМОЖНО", (255, 255, 255))]
HL = [(120, 255, 120), (255, 225, 60), (90, 220, 255), (255, 120, 200)]  # цвета подсветки слов


def font(name, size, weight=None):
    f = ImageFont.truetype(f"{ASSETS}/{name}", size)
    if weight:
        f.set_variation_by_axes([weight])
    return f

F_HEAD = font("RussoOne.ttf", 118)
F_SUB = font("Montserrat.ttf", 84, 900)
F_LAD = font("Montserrat.ttf", 64, 900)
F_GRID = font("Montserrat.ttf", 70, 800)
F_TIMER = font("Montserrat.ttf", 44, 900)
F_PLATE = font("Montserrat.ttf", 420, 900)

# ---------- аудио ----------
def load_wav(p):
    with wave.open(p) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return a

voices = [load_wav(f"{TTS}/l{i}.wav") for i in range(5)]
vdur = [len(v) / SR for v in voices]

# ---------- таймлайн ----------
TIMER, REVEAL = 2.0, 0.6
ev = {}
t = 0.15
ev["v0"] = t; t += vdur[0] + 0.05
lv = []
for i in range(3):
    s = t
    voice = t + 0.05
    ts = voice + vdur[i + 1] - 0.1
    te = ts + TIMER
    re = te + (REVEAL if i < 2 else 0)
    lv.append(dict(start=s, voice=voice, card=s + 0.75, ts=ts, te=te, re=re))
    t = re
ev["v4"] = t + 0.02
END = ev["v4"] + vdur[4] + 0.35
NF = int(END * FPS)
voice_starts = [ev["v0"]] + [l["voice"] for l in lv] + [ev["v4"]]
print("duration", round(END, 2))

n = int(END * SR) + SR
vtrack = np.zeros(n, np.float32)
for st, v in zip(voice_starts, voices):
    i0 = int(st * SR); vtrack[i0:i0 + len(v)] += v
# огибающая для липсинка
env = np.abs(vtrack)
win = int(SR / 30)
env = np.convolve(env, np.ones(win) / win, "same")
env = env / (env.max() + 1e-6)

def tone(f, d, decay=8.0, amp=0.5):
    tt = np.arange(int(d * SR)) / SR
    return amp * np.sin(2 * np.pi * f * tt) * np.exp(-decay * tt)

def mixs(*sigs):
    out = np.zeros(max(len(x) for x in sigs), np.float32)
    for x in sigs: out[:len(x)] += x
    return out

sfx = np.zeros(n, np.float32)
def put(sig, at, g=1.0):
    i0 = int(at * SR); sfx[i0:i0 + len(sig)] += g * sig[: max(0, n - i0)]
tick = mixs(tone(1500, 0.05, 60, 0.6), tone(3000, 0.03, 90, 0.3))
ding = mixs(tone(1320, 0.7, 5, 0.45), tone(1980, 0.7, 6, 0.25), tone(2640, 0.5, 8, 0.12))
tt = np.arange(int(0.12 * SR)) / SR
pop = 0.5 * np.sin(2 * np.pi * (700 - 3000 * tt) * tt) * np.exp(-25 * tt)
nz = np.random.randn(int(0.25 * SR)).astype(np.float32)
whoosh = np.convolve(nz, np.ones(30) / 30, "same") * np.hanning(len(nz)) * 0.9
put(whoosh, 0.0, 0.6)
for i, l in enumerate(lv):
    put(whoosh, l["start"], 0.5); put(pop, l["card"], 0.8)
    for k in range(3):
        put(tick, l["ts"] + k * TIMER / 3, 0.9)
    if i < 2:
        put(ding, l["te"], 0.9)
put(pop, ev["v4"], 0.8)

# музыкальная подложка: весёлый детский поп, 140 bpm, C-G-Am-F
bpm = 140; beat = 60 / bpm; e8 = beat / 2
mus = np.zeros(n, np.float32)
def add(sig, at, g=1.0):
    i0 = int(at * SR)
    if i0 >= n: return
    mus[i0:i0 + len(sig)] += g * sig[: n - i0]
def marimba(f, d=0.28):
    tt = np.arange(int(d * SR)) / SR
    return (np.sin(2 * np.pi * f * tt) + 0.35 * np.sin(2 * np.pi * 4 * f * tt) * np.exp(-40 * tt)) * np.exp(-11 * tt)
kt = np.arange(int(0.2 * SR)) / SR
KICK = np.sin(2 * np.pi * (48 + 140 * np.exp(-35 * kt)) * kt) * np.exp(-12 * kt)
cl = np.random.randn(int(0.15 * SR)).astype(np.float32)
CLAP = np.convolve(cl, [1, -1], "same") * np.exp(-np.arange(len(cl)) / SR * 28)
HAT = np.convolve(np.random.randn(int(0.05 * SR)), [1, -1], "same") * np.exp(-np.arange(int(0.05 * SR)) / SR * 90)
CH = [(261.6, 329.6, 392.0), (196.0, 246.9, 293.7), (220.0, 261.6, 329.6), (174.6, 220.0, 261.6)]
MEL = [0, 1, 2, 1, 2, 0, 1, 2]  # индексы нот аккорда для 8-х
PAT = [1, 0, 1, 1, 0, 1, 1, 0]
for bar in range(int(END / (4 * beat)) + 2):
    ch = CH[bar % 4]; t0 = bar * 4 * beat
    for k in range(8):
        at = t0 + k * e8
        if k % 2 == 0: add(KICK, at, 0.9)
        if k in (2, 6): add(CLAP, at, 0.35)
        add(HAT, at, 0.18 if k % 2 else 0.1)
        add(tone(ch[0] / 2 if k % 2 == 0 else ch[0], e8 * 0.9, 9, 0.38), at)  # прыгучий бас октавами
        if PAT[(k + bar) % 8]:
            f = ch[MEL[k]] * 2 * (2 if (bar % 2 and k == 7) else 1)
            add(marimba(f), at, 0.22)
    for nt in ch:  # мягкий аккорд-пэд
        add(tone(nt, 4 * beat, 1.2, 0.05), t0)
duck = 1 - 0.4 * np.clip(np.convolve(np.abs(vtrack) > 0.02, np.ones(SR // 5) / (SR // 5), "same"), 0, 1)
mix = vtrack * 1.0 + sfx * 0.5 + mus * 0.34 * duck
mix = mix[: int(END * SR)]
mix = mix / max(1.0, np.abs(mix).max() / 0.95)
with wave.open("/tmp/_quiz_audio.wav", "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())

# ---------- графика: статика ----------
def lerp(a, b, k): return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))

def make_bg():
    g = np.zeros((H, W, 3), np.float32)
    top, mid, bot = np.array([58, 18, 98]), np.array([140, 35, 120]), np.array([230, 80, 90])
    for y in range(H):
        k = y / H
        c = top + (mid - top) * (k / 0.55) if k < 0.55 else mid + (bot - mid) * ((k - 0.55) / 0.45)
        g[y] = c
    bg = Image.fromarray(g.astype(np.uint8)).convert("RGBA")
    bok = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(bok)
    for _ in range(26):
        x, y, r = random.randint(0, W), random.randint(300, H), random.randint(40, 120)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 200, 230, random.randint(18, 45)))
    bok = bok.filter(ImageFilter.GaussianBlur(14))
    return Image.alpha_composite(bg, bok)

def make_qmarks():
    lay = Image.new("RGBA", (W, H * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for _ in range(70):
        f = font("Montserrat.ttf", random.randint(50, 120), 900)
        d.text((random.randint(-20, W), random.randint(0, H * 2)), "?", font=f, fill=(255, 255, 255, random.randint(14, 34)))
    lay = lay.filter(ImageFilter.GaussianBlur(1.2))
    lay.paste(lay.crop((0, 0, W, H)), (0, H))  # бесшовная прокрутка
    return lay

def make_header():
    return make_glossy("МОЗГО-ТЕСТ", F_HEAD, (255, 196, 40), depth=14, stroke=10)[0]

def rrect(d, box, r, **kw): d.rounded_rectangle(box, r, **kw)

def make_grid_card(sym, odd, rows, cols, odd_rc):
    cw, ch = 760, 600
    card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0)); d = ImageDraw.Draw(card)
    rrect(d, (8, 14, cw - 2, ch - 2), 46, fill=(40, 8, 60, 140))
    rrect(d, (0, 0, cw - 10, ch - 16), 46, fill=(255, 255, 255, 255), outline=(255, 210, 90, 255), width=8)
    cell = []
    for r in range(rows):
        for c in range(cols):
            x = 60 + (cw - 130) * (c + 0.5) / cols; y = 45 + (ch - 110) * (r + 0.5) / rows
            s = odd if (r, c) == odd_rc else sym
            d.text((x, y), s, font=F_GRID, fill=(30, 20, 45), anchor="mm")
            if (r, c) == odd_rc: cell = (x, y)
    return card, cell

def make_plate(num="74"):
    S = 640
    plate = Image.new("RGBA", (S + 40, S + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(plate)
    d.ellipse((14, 20, S + 30, S + 36), fill=(40, 8, 60, 140))
    d.ellipse((6, 6, S + 22, S + 22), fill=(255, 248, 235, 255), outline=(255, 210, 90, 255), width=8)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).text((S / 2, S / 2 + 10), num, font=F_PLATE, fill=255, anchor="mm")
    m = np.array(mask)
    ins = [(84, 150, 60), (104, 168, 70), (70, 135, 55), (120, 178, 80), (95, 160, 65)]
    out = [(240, 150, 80), (232, 128, 66), (246, 176, 100), (225, 110, 60), (244, 190, 115), (236, 160, 88)]
    pts = []; cx = cy = S / 2; R = S / 2 - 18
    grid = {}
    for _ in range(40000):
        r = random.uniform(4.5, 12); a = random.uniform(0, 2 * math.pi); q = math.sqrt(random.random()) * (R - r)
        x, y = cx + q * math.cos(a), cy + q * math.sin(a)
        gx, gy = int(x // 26), int(y // 26); ok = True
        for i in range(gx - 1, gx + 2):
            for j in range(gy - 1, gy + 2):
                for (px, py, pr) in grid.get((i, j), []):
                    if (px - x) ** 2 + (py - y) ** 2 < (pr + r + 2.0) ** 2: ok = False; break
                if not ok: break
            if not ok: break
        if ok:
            grid.setdefault((gx, gy), []).append((x, y, r)); pts.append((x, y, r))
    for x, y, r in pts:
        col = random.choice(ins if m[int(y), int(x)] > 128 else out)
        d.ellipse((x - r + 20, y - r + 20, x + r + 20, y + r + 20), fill=col)
    return plate

def make_bubble():
    b = Image.new("RGBA", (360, 300), (0, 0, 0, 0)); d = ImageDraw.Draw(b)
    d.ellipse((20, 20, 340, 240), fill=(255, 80, 150)); d.polygon([(90, 200), (60, 290), (160, 225)], fill=(255, 80, 150))
    for i in range(3):
        x = 110 + i * 70; d.ellipse((x - 24, 106, x + 24, 154), fill=(255, 255, 255))
    return b

BG = make_bg(); QM = make_qmarks()
CARD1, ODD1 = make_grid_card("Ш", "Щ", 6, 6, (3, 4))
CARD2, ODD2 = make_grid_card("96", "69", 6, 5, (1, 1))
PLATE = make_plate("74"); BUBBLE = make_bubble()
TASK_CY = 640

# ---------- маскот: мозг (оригинальный персонаж) ----------
BRAIN = [(0, 0, 150, 110), (-95, -40, 80, 75), (95, -40, 80, 75), (-40, -80, 85, 70), (45, -85, 85, 70),
         (-120, 30, 60, 60), (120, 30, 60, 60), (0, 60, 120, 60)]

def draw_mascot(img, cx, cy, mouth, blink, t):
    d = ImageDraw.Draw(img)
    O = (60, 12, 50); P = (255, 140, 180); P2 = (225, 95, 145)
    d.ellipse((cx - 150, cy + 300, cx + 150, cy + 335), fill=(40, 5, 40, 90))
    sw = math.sin(t * 6) * 4
    for sx in (-1, 1):  # ноги
        d.line((cx + sx * 50, cy + 120, cx + sx * 60, cy + 290), fill=O, width=18)
        d.ellipse((cx + sx * 60 - 42 + sx * 12, cy + 278, cx + sx * 60 + 42 + sx * 12, cy + 318), fill=(255, 220, 60), outline=O, width=6)
    for sx in (-1, 1):  # руки
        ang = 0.6 + 0.25 * math.sin(t * 5 + sx)
        x2 = cx + sx * (190 + 50 * math.cos(ang)); y2 = cy + 40 + 80 * math.sin(ang) + sw
        d.line((cx + sx * 150, cy + 20, x2, y2), fill=O, width=16)
        d.ellipse((x2 - 22, y2 - 22, x2 + 22, y2 + 22), fill=P, outline=O, width=6)
    for (x, y, rx, ry) in BRAIN:
        d.ellipse((cx + x - rx - 9, cy + y - ry - 9, cx + x + rx + 9, cy + y + ry + 9), fill=O)
    for (x, y, rx, ry) in BRAIN:
        d.ellipse((cx + x - rx, cy + y - ry, cx + x + rx, cy + y + ry), fill=P)
    for (x, y, a0, a1) in [(-90, -60, 200, 320), (60, -95, 190, 300), (-20, -40, 20, 160), (110, -10, 200, 330), (-130, 10, 250, 360)]:
        d.arc((cx + x - 45, cy + y - 30, cx + x + 45, cy + y + 30), a0, a1, fill=P2, width=7)
    ey = cy - 5
    for sx in (-1, 1):
        ex = cx + sx * 55; h = 46 * (1 - blink) + 4
        d.ellipse((ex - 38, ey - h, ex + 38, ey + h), fill=(255, 255, 255), outline=O, width=6)
        if blink < 0.7:
            d.ellipse((ex - 16 + sx * 4, ey - 14, ex + 16 + sx * 4, ey + 18), fill=(20, 10, 30))
            d.ellipse((ex - 6 + sx * 4, ey - 10, ex + 4 + sx * 4, ey), fill=(255, 255, 255))
    mh = 8 + 46 * mouth
    d.rounded_rectangle((cx - 40, cy + 62 - mh / 2, cx + 40, cy + 62 + mh / 2), int(min(mh / 2, 30)), fill=(120, 15, 45), outline=O, width=6)
    if mouth > 0.35:
        d.ellipse((cx - 22, cy + 62 + mh / 2 - 22, cx + 22, cy + 62 + mh / 2 - 4), fill=(255, 100, 120))

# ---------- элементы ----------
def ease_back(x):
    x = min(max(x, 0), 1); c1 = 1.70158; c3 = c1 + 1
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2

def paste_center(img, lay, cx, cy, s=1.0, alpha=1.0):
    if s <= 0.02 or alpha <= 0: return
    if s != 1.0:
        lay = lay.resize((max(1, int(lay.width * s)), max(1, int(lay.height * s))), Image.BILINEAR)
    if alpha < 1:
        lay = lay.copy(); lay.putalpha(lay.getchannel("A").point(lambda v: int(v * alpha)))
    img.alpha_composite(lay, (int(cx - lay.width / 2), int(cy - lay.height / 2)))

def draw_ladder(img, cur, t_in, done):
    d = ImageDraw.Draw(img)
    for i, (name, col) in enumerate(LEVELS):
        k = ease_back((t_in - i * 0.12) / 0.35)
        if k <= 0: continue
        y = TASK_CY - 170 + i * 150
        x = W / 2 + (1 - k) * 300
        if i == cur:
            bb = F_LAD.getbbox(name, anchor="mm")
            rrect(d, (x + bb[0] - 34, y + bb[1] - 22, x + bb[2] + 34, y + bb[3] + 22), 26, fill=(30, 5, 40, 230), outline=col, width=8)
            d.text((x, y), name, font=F_LAD, fill=col, anchor="mm", stroke_width=4, stroke_fill=(30, 5, 40))
        else:
            c = col + (110,) if i not in done else (200, 180, 210, 120)
            d.text((x, y), name, font=F_LAD, fill=c, anchor="mm", stroke_width=3, stroke_fill=(30, 5, 40, 120))
            if i in done:
                bb = F_LAD.getbbox(name, anchor="mm")
                d.line((x + bb[0] - 10, y + 4, x + bb[2] + 10, y + 4), fill=(255, 255, 255, 200), width=7)

def draw_timer(img, frac_left):
    d = ImageDraw.Draw(img)
    x0, x1, y = 230, 880, TASK_CY + 400
    rrect(d, (x0, y - 24, x1, y + 24), 24, fill=(35, 8, 50, 230), outline=(255, 255, 255), width=5)
    col = (90, 230, 110) if frac_left > 0.66 else (255, 200, 50) if frac_left > 0.33 else (255, 70, 80)
    xe = x0 + 6 + (x1 - x0 - 12) * frac_left
    if xe > x0 + 30:
        rrect(d, (x0 + 6, y - 17, xe, y + 17), 17, fill=col)
        for sx in range(int(x0) + 10, int(xe) - 10, 34):
            d.line((sx, y + 14, sx + 18, y - 14), fill=tuple(min(255, c + 50) for c in col), width=8)
    num = max(1, math.ceil(frac_left * 3 - 1e-6))
    d.ellipse((x0 - 52, y - 46, x0 + 40, y + 46), fill=(255, 255, 255), outline=(35, 8, 50), width=6)
    d.text((x0 - 6, y + 2), str(num), font=F_TIMER, fill=(35, 8, 50), anchor="mm")

def draw_circle_reveal(img, cx, cy, p):
    d = ImageDraw.Draw(img)
    r = 70
    d.arc((cx - r, cy - r, cx + r, cy + r), -90, -90 + 360 * min(p * 1.6, 1), fill=(255, 40, 60), width=11)

# слова субтитров с примерными таймингами
import json, os
WORDS = json.load(open(f"{TTS}/words.json")) if os.path.exists(f"{TTS}/words.json") else {}
SUBS = []
for li, (st, dur) in enumerate(zip(voice_starts, vdur)):
    words = LINES[li].upper().replace("!", "").replace(".", "").split()
    wts = [len(w) + 2.5 for w in words]; tot = sum(wts); acc = st + 0.08
    wj = WORDS.get(str(li))
    if wj and len(wj) == len(words):  # точные тайминги из Whisper
        for wi, (w, (_, ws, we)) in enumerate(zip(words, wj)):
            SUBS.append(dict(line=li, i=wi, w=w, s=st + ws, e=st + we))
        continue
    for wi, (w, wt) in enumerate(zip(words, wts)):
        d_ = (dur - 0.2) * wt / tot
        SUBS.append(dict(line=li, i=wi, w=w, s=acc, e=acc + d_)); acc += d_

def _shade(c, k):  # k>0 светлее, k<0 темнее
    return tuple(int(v + (255 - v) * k) if k > 0 else int(v * (1 + k)) for v in c[:3])

def make_glossy(text, fnt, col, depth=12, stroke=9, outline=(28, 6, 40)):
    """Объёмный глянцевый текст: выдавливание + обводка + градиент + блик + фаска."""
    bb = fnt.getbbox(text)
    pad = stroke + 14
    w, h = bb[2] - bb[0] + pad * 2, bb[3] - bb[1] + pad * 2 + depth
    ox, oy = pad - bb[0], pad - bb[1]
    face = Image.new("L", (w, h), 0); ImageDraw.Draw(face).text((ox, oy), text, font=fnt, fill=255)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    # тень
    sh = Image.new("L", (w, h), 0); dsh = ImageDraw.Draw(sh)
    dsh.text((ox, oy + depth + 6), text, font=fnt, fill=150, stroke_width=stroke, stroke_fill=150)
    lay.paste((15, 0, 25, 255), (0, 0), sh.filter(ImageFilter.GaussianBlur(7)))
    d = ImageDraw.Draw(lay)
    for k in range(depth + 1):  # обводка всего объёма
        d.text((ox, oy + k), text, font=fnt, fill=outline, stroke_width=stroke, stroke_fill=outline)
    side = _shade(col, -0.5)
    for k in range(depth, 0, -1):  # боковина
        d.text((ox, oy + k), text, font=fnt, fill=_shade(side, -0.25 * k / depth))
    # лицевая сторона: вертикальный градиент
    gy = np.linspace(0, 1, h)[:, None]
    c_top, c_mid, c_bot = np.array(_shade(col, 0.45)), np.array(col[:3]), np.array(_shade(col, -0.18))
    t0, t1 = oy / h, (oy + (bb[3] - bb[1])) / h
    u = np.clip((gy - t0) / max(t1 - t0, 1e-3), 0, 1)
    grad = np.where(u < 0.5, c_top + (c_mid - c_top) * (u / 0.5), c_mid + (c_bot - c_mid) * ((u - 0.5) / 0.5))
    gimg = Image.fromarray(np.broadcast_to(grad.reshape(h, 1, 3), (h, w, 3)).astype(np.uint8)).convert("RGBA")
    lay.paste(gimg, (0, 0), face)
    # стеклянный блик на верхней половине
    fa = np.array(face, np.float32) / 255
    gl = np.clip(1 - (u.squeeze() - 0.0) / 0.46, 0, 1) ** 0.6 * (u.squeeze() < 0.46)
    gloss = (fa * gl[:, None] * 120).astype(np.uint8)
    lay.alpha_composite(Image.merge("RGBA", [Image.new("L", (w, h), 255)] * 3 + [Image.fromarray(gloss)]))
    # фаска: светлая кромка по верхним краям
    shifted = Image.new("L", (w, h), 0); shifted.paste(face, (0, 4))
    edge = np.clip(fa - np.array(shifted, np.float32) / 255, 0, 1)
    lay.alpha_composite(Image.merge("RGBA", [Image.new("L", (w, h), 255)] * 3 + [Image.fromarray((edge * 210).astype(np.uint8))]))
    return lay, fa

_WCACHE = {}
def word_layer(w, col):
    key = (w, col)
    if key not in _WCACHE:
        lay, fa = make_glossy(w, F_SUB, col)
        yy, xx = np.mgrid[0:lay.height, 0:lay.width]
        _WCACHE[key] = (lay, fa, xx + 0.6 * yy)
    return _WCACHE[key]

def with_shine(entry, t, phase):
    """Бегущий блик по слову раз в ~1.4 c."""
    lay, fa, diag = entry
    p = ((t + phase) % 1.4) / 0.55
    if p > 1: return lay
    pos = -150 + p * (diag.max() + 300)
    a = np.exp(-((diag - pos) / 28) ** 2) * fa * 235
    out = lay.copy()
    out.alpha_composite(Image.merge("RGBA", [Image.new("L", lay.size, 255)] * 3 + [Image.fromarray(a.astype(np.uint8))]))
    return out

def draw_subs(img, t):
    cur = None
    for s in SUBS:
        if s["s"] - 0.02 <= t < s["e"] + 0.25: cur = s
        if s["s"] > t: break
    if not cur: return
    line = [s for s in SUBS if s["line"] == cur["line"]]
    c0 = (cur["i"] // 2) * 2
    chunk = line[c0:c0 + 2]
    k = ease_back((t - chunk[0]["s"]) / 0.22)
    gap = 26
    lays = []
    for s in chunk:
        active = s is cur
        col = HL[(cur["line"] + s["i"]) % len(HL)] if active else (255, 255, 255)
        pk = ease_back((t - s["s"]) / 0.16) if active else 1.0
        sc = k * ((1.0 + 0.16 * pk) if active else 0.95)
        ent = word_layer(s["w"], col)
        lays.append((with_shine(ent, t, s["i"] * 0.25 + cur["line"] * 0.5), sc, s["i"]))
    total = sum(l.width * sc - 46 * sc for l, sc, _ in lays) + gap * (len(lays) - 1)
    fit = min(1.0, (W - 140) / max(total, 1))
    lays = [(l, sc * fit, wi) for l, sc, wi in lays]
    total = total * fit
    sway = math.sin(t * 2.3) * 14
    x = W / 2 - total / 2 + sway; y = 1170
    for lay, sc, wi in lays:
        ww = (lay.width - 46) * sc
        ang = math.sin(t * 3.4 + wi * 1.9) * 7          # качание из стороны в сторону
        dy = math.sin(t * 5.2 + wi * 1.3) * 12          # подпрыгивание
        L = lay.resize((max(1, int(lay.width * sc)), max(1, int(lay.height * sc))), Image.BICUBIC)
        L = L.rotate(ang, resample=Image.BICUBIC, expand=True)
        img.alpha_composite(L, (int(x + ww / 2 - L.width / 2), int(y + dy - L.height / 2)))
        x += ww + gap

def blink_at(t):
    for b in (1.3, 4.1, 7.6, 10.2, 13.9, 17.4):
        if b <= t < b + 0.14: return 1 - abs((t - b) / 0.07 - 1)
    return 0.0

HEAD = make_header()

# ---------- рендер ----------
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                       "-i", "/tmp/_quiz_audio.wav", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-shortest", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for fi in range(NF):
    t = fi / FPS
    img = BG.copy()
    off = int((t * 40) % H)
    img.alpha_composite(QM.crop((0, off, W, off + H)))
    # шапка + прогресс-штрихи
    hs = ease_back(t / 0.4)
    paste_center(img, HEAD, W / 2, 120, hs)
    d = ImageDraw.Draw(img)
    lvl_now = sum(1 for l in lv if t >= l["start"])
    for i in range(3):
        col = LEVELS[i][1] if i < lvl_now else (255, 255, 255, 70)
        d.rounded_rectangle((W / 2 - 150 + i * 105, 212, W / 2 - 150 + i * 105 + 85, 224), 6, fill=col)
    # центр
    if t < lv[0]["start"]:
        draw_ladder(img, -1, t - 0.25, set())
    for i, l in enumerate(lv):
        nxt = lv[i + 1]["start"] if i < 2 else ev["v4"]
        if not (l["start"] <= t < nxt): continue
        if t < l["card"]:
            draw_ladder(img, i, 1.0, set(range(i)))
        else:
            k = ease_back((t - l["card"]) / 0.32)
            lay, odd = [(CARD1, ODD1), (CARD2, ODD2), (PLATE, None)][i]
            paste_center(img, lay, W / 2, TASK_CY, k)
            if l["ts"] <= t < l["te"]:
                draw_timer(img, 1 - (t - l["ts"]) / TIMER)
            if odd and t >= l["te"]:
                ox = W / 2 - lay.width / 2 + odd[0]; oy = TASK_CY - lay.height / 2 + odd[1]
                draw_circle_reveal(img, ox, oy, (t - l["te"]) / REVEAL)
                ImageDraw.Draw(img).text((W / 2, TASK_CY + 400), "УСПЕЛ?", font=F_LAD, fill=(120, 255, 120), anchor="mm", stroke_width=8, stroke_fill=(25, 5, 35))
    if t >= ev["v4"]:
        k = ease_back((t - ev["v4"]) / 0.3)
        paste_center(img, PLATE, W / 2, TASK_CY - 60, 0.72, 0.9)
        paste_center(img, BUBBLE, W / 2 + 230, TASK_CY + 180, k * (1 + 0.04 * math.sin(t * 10)))
    draw_subs(img, t)
    m = float(env[min(int(t * SR), len(env) - 1)])
    mouth = min(1.0, m * 2.2) if m > 0.06 else 0.0
    bob = math.sin(t * 2 * math.pi * 1.1) * 8
    draw_mascot(img, W / 2, 1520 + bob, mouth, blink_at(t), t)
    ff.stdin.write(img.convert("RGB").tobytes())
ff.stdin.close(); ff.wait()
print("done", OUT, NF, "frames")
