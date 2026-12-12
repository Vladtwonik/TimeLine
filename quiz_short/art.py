"""Графика: глянцевые плашки уровней со смайликами и милый маскот-мозг.

Всё рисуется с суперсэмплингом (SS) и уменьшается — края гладкие.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

SS = 4
OUT = (40, 8, 45)


def _down(img, size):
    return img.resize(size, Image.LANCZOS)


def _shade(c, k):
    return tuple(int(v + (255 - v) * k) if k > 0 else int(v * (1 + k)) for v in c[:3])


def _vgrad(size, top, bot, y0=0.0, y1=1.0):
    w, h = size
    u = np.clip((np.linspace(0, 1, h) - y0) / max(y1 - y0, 1e-3), 0, 1)[:, None]
    g = np.array(top) + (np.array(bot) - np.array(top)) * u
    return Image.fromarray(np.broadcast_to(g.reshape(h, 1, 3), (h, w, 3)).astype(np.uint8)).convert("RGBA")


def _fill(img, mask, top, bot, y0=0.0, y1=1.0):
    img.paste(_vgrad(img.size, top, bot, y0, y1), (0, 0), mask)


def _white(img, alpha_arr):
    a = Image.fromarray(np.clip(alpha_arr, 0, 255).astype(np.uint8))
    img.alpha_composite(Image.merge("RGBA", [Image.new("L", img.size, 255)] * 3 + [a]))


# ---------------- смайлики ----------------
def make_icon(kind, size=150):
    S = size * SS
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c, r = S / 2, S * 0.40
    lw = int(S * 0.035)
    if kind == "demon":  # рога за головой
        for sx in (-1, 1):
            horn = [(c + sx * r * 0.45, c - r * 0.55), (c + sx * r * 1.05, c - r * 1.22), (c + sx * r * 0.88, c - r * 0.35)]
            d.polygon(horn, fill=OUT)
            inner = [(c + sx * r * 0.52, c - r * 0.58), (c + sx * r * 0.98, c - r * 1.08), (c + sx * r * 0.82, c - r * 0.42)]
            d.polygon(inner, fill=(250, 235, 220))
    face = Image.new("L", (S, S), 0)
    ImageDraw.Draw(face).ellipse((c - r, c - r, c + r, c + r), fill=255)
    d.ellipse((c - r - lw, c - r - lw + S * 0.02, c + r + lw, c + r + lw + S * 0.02), fill=OUT)
    pal = {"easy": ((255, 236, 120), (255, 190, 40)), "mid": ((255, 230, 110), (250, 175, 40)),
           "hard": ((255, 160, 90), (235, 70, 50)), "demon": ((200, 40, 70), (90, 0, 30))}[kind]
    _fill(img, face, pal[0], pal[1], (c - r) / S, (c + r) / S)
    # блики
    g = Image.new("L", (S, S), 0)
    ImageDraw.Draw(g).ellipse((c - r * 0.62, c - r * 0.88, c + r * 0.1, c - r * 0.42), fill=120)
    img.alpha_composite(Image.merge("RGBA", [Image.new("L", (S, S), 255)] * 3 + [g.filter(ImageFilter.GaussianBlur(S * 0.01))]))
    d = ImageDraw.Draw(img)
    ex, ey, er = r * 0.38, c - r * 0.12, r * 0.16
    dark = (60, 25, 20)
    if kind == "easy":  # счастливые глаза ^^ + широкая улыбка + румянец
        for sx in (-1, 1):
            d.arc((c + sx * ex - er, ey - er * 0.6, c + sx * ex + er, ey + er * 1.4), 200, 340, fill=dark, width=int(S * 0.04))
        d.chord((c - r * 0.5, c - r * 0.05, c + r * 0.5, c + r * 0.65), 0, 180, fill=(140, 30, 40))
        d.chord((c - r * 0.28, c + r * 0.28, c + r * 0.28, c + r * 0.62), 0, 180, fill=(255, 110, 120))
        for sx in (-1, 1):
            d.ellipse((c + sx * r * 0.62 - r * 0.16, c + r * 0.12, c + sx * r * 0.62 + r * 0.16, c + r * 0.3), fill=(255, 130, 110))
    elif kind == "mid":  # подмигивает
        d.ellipse((c - ex - er * 0.7, ey - er, c - ex + er * 0.7, ey + er), fill=dark)
        d.ellipse((c - ex - er * 0.25, ey - er * 0.7, c - ex + er * 0.15, ey - er * 0.25), fill=(255, 255, 255))
        d.arc((c + ex - er, ey - er * 0.4, c + ex + er, ey + er * 1.2), 200, 340, fill=dark, width=int(S * 0.035))
        d.arc((c - r * 0.42, c + r * 0.0, c + r * 0.42, c + r * 0.5), 20, 160, fill=dark, width=int(S * 0.035))
    elif kind == "hard":  # злые брови, сжатые зубы, капля пота
        for sx in (-1, 1):
            d.ellipse((c + sx * ex - er * 0.7, ey - er * 0.6, c + sx * ex + er * 0.7, ey + er * 1.2), fill=dark)
            d.line((c + sx * ex * 1.6, ey - er * 1.8, c + sx * ex * 0.4, ey - er * 0.8), fill=dark, width=int(S * 0.04))
        d.rounded_rectangle((c - r * 0.48, c + r * 0.25, c + r * 0.48, c + r * 0.6), int(r * 0.12), fill=(255, 255, 255), outline=dark, width=int(S * 0.02))
        for k in (-0.24, 0, 0.24):
            d.line((c + r * k, c + r * 0.27, c + r * k, c + r * 0.58), fill=dark, width=int(S * 0.012))
        d.line((c - r * 0.46, c + r * 0.42, c + r * 0.46, c + r * 0.42), fill=dark, width=int(S * 0.012))
        dx, dy = c + r * 0.78, c - r * 0.55
        d.polygon([(dx, dy - r * 0.3), (dx - r * 0.13, dy), (dx + r * 0.13, dy)], fill=(120, 200, 255))
        d.ellipse((dx - r * 0.14, dy - r * 0.12, dx + r * 0.14, dy + r * 0.16), fill=(120, 200, 255))
    else:  # демон: светящиеся глаза, злая улыбка с клыками
        for sx in (-1, 1):
            eye = [(c + sx * ex * 0.35, ey - er * 0.1), (c + sx * ex * 1.55, ey - er * 1.3), (c + sx * ex * 1.45, ey + er * 0.9)]
            d.polygon(eye, fill=(255, 230, 60))
            d.ellipse((c + sx * ex * 1.05 - er * 0.3, ey - er * 0.3, c + sx * ex * 1.05 + er * 0.3, ey + er * 0.5), fill=(200, 0, 0))
        d.chord((c - r * 0.62, c - r * 0.1, c + r * 0.62, c + r * 0.72), 0, 180, fill=(30, 0, 8))
        for k in (-0.38, 0.38):
            d.polygon([(c + r * k - r * 0.11, c + r * 0.3), (c + r * k + r * 0.11, c + r * 0.3), (c + r * k, c + r * 0.52)], fill=(255, 255, 255))
    out = _down(img, (size, size))
    if kind == "demon":  # красное свечение
        glow = Image.new("RGBA", out.size, (255, 40, 20, 0))
        glow.putalpha(out.getchannel("A").filter(ImageFilter.GaussianBlur(8)).point(lambda v: min(255, v * 2)))
        glow.alpha_composite(out)
        out = glow
    return out


# ---------------- плашки уровней ----------------
LADDER = [("ЛЁГКИЙ", (60, 205, 95), "easy"), ("СРЕДНИЙ", (255, 175, 30), "mid"),
          ("СЛОЖНЫЙ", (255, 70, 70), "hard"), ("НЕВОЗМОЖНО", (110, 10, 35), "demon")]


def make_pill(w, h, col, depth=12, demon=False):
    W_, H_ = (w + 40) * SS, (h + depth + 40) * SS
    x0, y0, x1, y1 = 20 * SS, 16 * SS, (20 + w) * SS, (16 + h) * SS
    R = h * SS // 2
    img = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    o = 7 * SS; dp = depth * SS
    edge = (255, 70, 40) if demon else OUT
    d.rounded_rectangle((x0 - o, y0 - o, x1 + o, y1 + dp + o), R + o, fill=edge)
    if demon:
        d.rounded_rectangle((x0 - o + 3 * SS, y0 - o + 3 * SS, x1 + o - 3 * SS, y1 + dp + o - 3 * SS), R + o, fill=OUT)
    d.rounded_rectangle((x0, y0 + dp, x1, y1 + dp), R, fill=_shade(col, -0.45))
    face = Image.new("L", (W_, H_), 0)
    ImageDraw.Draw(face).rounded_rectangle((x0, y0, x1, y1), R, fill=255)
    top, bot = (_shade(col, 0.35), _shade(col, -0.15)) if not demon else ((170, 25, 55), (45, 0, 15))
    _fill(img, face, top, bot, y0 / H_, y1 / H_)
    gl = Image.new("L", (W_, H_), 0)
    ImageDraw.Draw(gl).rounded_rectangle((x0 + 18 * SS, y0 + 7 * SS, x1 - 18 * SS, y0 + h * SS * 0.48), R // 2, fill=255)
    a = np.array(gl, np.float32) / 255 * np.linspace(150, 40, H_)[:, None]
    _white(img, a)
    return _down(img, (w + 40, h + depth + 40))


def make_badge(idx, glossy, fnt):
    name, col, kind = LADDER[idx]
    w, h = 600, 104
    pill = make_pill(w, h, col, demon=(kind == "demon"))
    tcol = (255, 150, 40) if kind == "demon" else (255, 255, 255)
    txt = glossy(name, fnt, tcol, depth=6, stroke=7)[0]
    icon = make_icon(kind, 170)
    lay = Image.new("RGBA", (w + 140, 200), (0, 0, 0, 0))
    lay.alpha_composite(pill, (100, 200 // 2 - (h + 12 + 40) // 2 + 6))
    tw = min(txt.width, w - 150)
    if txt.width > tw:
        txt = txt.resize((tw, int(txt.height * tw / txt.width)), Image.LANCZOS)
    lay.alpha_composite(txt, (100 + 20 + 120 + (w - 120) // 2 - txt.width // 2, 100 - txt.height // 2 - 2))
    lay.alpha_composite(icon, (40, 100 - 85 - 4))
    return lay


def grey(lay, alpha=0.55):
    g = ImageOps.grayscale(lay.convert("RGB")).point(lambda v: int(90 + v * 0.45))
    out = Image.merge("RGBA", [g, g, g, lay.getchannel("A").point(lambda v: int(v * alpha))])
    return out


def red_aura(lay):
    a = lay.getchannel("A").filter(ImageFilter.GaussianBlur(22)).point(lambda v: min(255, int(v * 1.6)))
    return Image.merge("RGBA", [Image.new("L", lay.size, 255), Image.new("L", lay.size, 40), Image.new("L", lay.size, 20), a])


# ---------------- маскот ----------------
MW, MH = 560, 660
MCX, MCY = 280, 270
LOBES = [(0, 20, 200, 140), (-120, -60, 95, 85), (-40, -105, 95, 80), (50, -105, 95, 80), (125, -60, 95, 85),
         (-165, 30, 62, 72), (165, 30, 62, 72), (0, 92, 170, 72)]
PINK_T, PINK_B = (255, 190, 215), (245, 115, 165)
LINE = (140, 40, 90)


def _P(x, y):
    return ((MCX + x) * SS, (MCY + y) * SS)


def _ell(d, x, y, rx, ry, **kw):
    d.ellipse(((MCX + x - rx) * SS, (MCY + y - ry) * SS, (MCX + x + rx) * SS, (MCY + y + ry) * SS), **kw)


def _limb(d, a, b, wdt, fill):
    d.line((*_P(*a), *_P(*b)), fill=LINE, width=(wdt + 14) * SS)
    for p in (a, b):
        _ell(d, p[0], p[1], (wdt + 14) / 2, (wdt + 14) / 2, fill=LINE)
    d.line((*_P(*a), *_P(*b)), fill=fill, width=wdt * SS)
    for p in (a, b):
        _ell(d, p[0], p[1], wdt / 2, wdt / 2, fill=fill)


def _body(dark=(225, 95, 150)):
    img = Image.new("RGBA", (MW * SS, MH * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _ell(d, 0, 305, 150, 22, fill=(40, 5, 40, 80))  # тень
    for sx in (-1, 1):  # ножки + кеды
        _limb(d, (sx * 60, 150), (sx * 66, 238), 44, PINK_B)
        _ell(d, sx * 76, 270, 64, 36, fill=LINE)
        _ell(d, sx * 76, 266, 57, 30, fill=(70, 205, 235))
        d.rounded_rectangle((*_P(sx * 76 - 62, 270), *_P(sx * 76 + 62, 298)), 13 * SS, fill=LINE)
        d.rounded_rectangle((*_P(sx * 76 - 56, 274), *_P(sx * 76 + 56, 292)), 9 * SS, fill=(255, 255, 255))
        _ell(d, sx * 60, 250, 16, 9, fill=(255, 255, 255))
    for sx in (-1, 1):  # ручки + перчатки
        _limb(d, (sx * 175, 70), (sx * 235, 125), 30, PINK_B)
        _ell(d, sx * 240, 132, 33, 33, fill=LINE)
        _ell(d, sx * 240, 132, 26, 26, fill=(255, 255, 255))
        _ell(d, sx * 246, 124, 8, 6, fill=(235, 235, 245))
    o = 9
    for (x, y, rx, ry) in LOBES:
        _ell(d, x, y, rx + o, ry + o, fill=LINE)
    m = Image.new("L", img.size, 0); dm = ImageDraw.Draw(m)
    for (x, y, rx, ry) in LOBES:
        _ell(dm, x, y, rx, ry, fill=255)
    _fill(img, m, PINK_T, PINK_B, (MCY - 190) / MH, (MCY + 165) / MH)
    d = ImageDraw.Draw(img)
    w7 = 7 * SS
    d.line([_P(0, -182), _P(-8, -150), _P(6, -120), _P(-4, -88)], fill=dark, width=w7, joint="curve")
    for (x, y, rx, ry, a0, a1) in [(-120, -70, 52, 34, 200, 330), (-60, -120, 40, 28, 190, 320), (60, -120, 40, 28, 220, 350),
                                   (125, -70, 52, 34, 210, 340), (-170, 10, 30, 40, 100, 250), (170, 10, 30, 40, 290, 80),
                                   (-115, -20, 40, 26, 20, 150), (115, -20, 40, 26, 30, 160)]:
        d.arc(((MCX + x - rx) * SS, (MCY + y - ry) * SS, (MCX + x + rx) * SS, (MCY + y + ry) * SS), a0, a1, fill=dark, width=w7)
    g = Image.new("L", img.size, 0); dg = ImageDraw.Draw(g)
    _ell(dg, -105, -105, 50, 26, fill=170)
    _ell(dg, -45, -140, 22, 13, fill=150)
    _ell(dg, 120, -95, 26, 14, fill=110)
    img.alpha_composite(Image.merge("RGBA", [Image.new("L", img.size, 255)] * 3 + [g.filter(ImageFilter.GaussianBlur(5 * SS))]))
    b = Image.new("L", img.size, 0); db = ImageDraw.Draw(b)
    for sx in (-1, 1):
        _ell(db, sx * 128, 92, 36, 20, fill=170)
    img.alpha_composite(Image.merge("RGBA", [Image.new("L", img.size, 255), Image.new("L", img.size, 95), Image.new("L", img.size, 140),
                                             b.filter(ImageFilter.GaussianBlur(6 * SS))]))
    return img


def _eyes(img, closed):
    d = ImageDraw.Draw(img)
    for sx in (-1, 1):
        x, y = sx * 68, 38
        if closed:
            d.arc(((MCX + x - 36) * SS, (MCY + y - 20) * SS, (MCX + x + 36) * SS, (MCY + y + 36) * SS), 200, 340,
                  fill=(55, 20, 50), width=11 * SS)
            continue
        _ell(d, x, y, 44, 54, fill=(55, 20, 50))
        _ell(d, x, y + 18, 30, 26, fill=(110, 50, 120))
        _ell(d, x, y + 12, 34, 36, fill=(55, 20, 50))
        _ell(d, x - 14, y - 20, 17, 19, fill=(255, 255, 255))
        _ell(d, x + 15, y + 18, 8, 8, fill=(255, 255, 255))


def _mouth(img, k):
    d = ImageDraw.Draw(img)
    x, y = 0, 104
    if k < 0.08:
        d.arc(((MCX - 30) * SS, (MCY + y - 26) * SS, (MCX + 30) * SS, (MCY + y + 14) * SS), 25, 155, fill=(110, 25, 60), width=9 * SS)
        return
    w, h = 30 + 10 * k, 12 + 40 * k
    box = ((MCX + x - w) * SS, (MCY + y - h) * SS, (MCX + x + w) * SS, (MCY + y + h) * SS)
    m = Image.new("L", img.size, 0); ImageDraw.Draw(m).chord(box, 0, 180, fill=255)
    mo = Image.new("RGBA", img.size, (0, 0, 0, 0)); dm = ImageDraw.Draw(mo)
    dm.chord((box[0] - 6 * SS, box[1] - 6 * SS, box[2] + 6 * SS, box[3] + 6 * SS), 0, 180, fill=LINE)
    dm.chord(box, 0, 180, fill=(120, 20, 55))
    tongue = Image.new("RGBA", img.size, (0, 0, 0, 0))
    _ell(ImageDraw.Draw(tongue), 0, y + h * 0.95, w * 0.6, h * 0.5, fill=(255, 110, 140))
    t2 = Image.new("RGBA", img.size, (0, 0, 0, 0)); t2.paste(tongue, (0, 0), m)
    mo.alpha_composite(t2)
    img.alpha_composite(mo)


TINTS = {
    "pink": ((255, 190, 215), (245, 115, 165), (140, 40, 90), (225, 95, 150)),
    "blue": ((190, 220, 255), (110, 160, 245), (40, 60, 140), (90, 130, 225)),
    "mint": ((200, 250, 225), (95, 205, 160), (25, 105, 80), (70, 175, 135)),
}


def _acc(img, acc):
    d = ImageDraw.Draw(img)
    O = (40, 20, 45)
    if acc == "glasses":
        for sx in (-1, 1):
            _ell(d, sx * 68, 38, 62, 62, outline=O, width=12 * SS)
            g = Image.new("L", img.size, 0); _ell(ImageDraw.Draw(g), sx * 68 - 20, 10, 18, 10, fill=120)
            img.alpha_composite(Image.merge("RGBA", [Image.new("L", img.size, 255)] * 3 + [g]))
        d.arc(((MCX - 16) * SS, (MCY + 20) * SS, (MCX + 16) * SS, (MCY + 44) * SS), 200, 340, fill=O, width=10 * SS)
    elif acc == "cap":
        box = ((MCX - 150) * SS, (MCY - 245) * SS, (MCX + 150) * SS, (MCY - 55) * SS)
        d.chord((box[0] - 9 * SS, box[1] - 9 * SS, box[2] + 9 * SS, box[3] + 9 * SS), 180, 360, fill=O)
        d.chord(box, 180, 360, fill=(235, 60, 70))
        _ell(d, 0, -235, 16, 10, fill=(255, 220, 60))
        d.rounded_rectangle((*_P(40, -165), *_P(255, -132)), 16 * SS, fill=O)
        d.rounded_rectangle((*_P(48, -159), *_P(247, -138)), 11 * SS, fill=(200, 40, 55))
        g = Image.new("L", img.size, 0); _ell(ImageDraw.Draw(g), -60, -205, 40, 16, fill=110)
        img.alpha_composite(Image.merge("RGBA", [Image.new("L", img.size, 255)] * 3 + [g.filter(ImageFilter.GaussianBlur(4 * SS))]))
    elif acc == "bow":
        cx, cy = 115, -165
        for sx in (-1, 1):
            tri = [_P(cx, cy), _P(cx + sx * 85, cy - 55), _P(cx + sx * 85, cy + 55)]
            d.polygon([_P(cx, cy), _P(cx + sx * 95, cy - 63), _P(cx + sx * 95, cy + 63)], fill=O)
            d.polygon(tri, fill=(255, 80, 140))
        _ell(d, cx, cy, 30, 30, fill=O); _ell(d, cx, cy, 22, 22, fill=(255, 120, 170))
    elif acc == "headphones":
        d.arc(((MCX - 215) * SS, (MCY - 250) * SS, (MCX + 215) * SS, (MCY + 150) * SS), 190, 350, fill=O, width=30 * SS)
        d.arc(((MCX - 207) * SS, (MCY - 242) * SS, (MCX + 207) * SS, (MCY + 142) * SS), 192, 348, fill=(90, 90, 110), width=16 * SS)
        for sx in (-1, 1):
            d.rounded_rectangle((*_P(sx * 215 - 34, -40), *_P(sx * 215 + 34, 70)), 26 * SS, fill=O)
            d.rounded_rectangle((*_P(sx * 215 - 26, -32), *_P(sx * 215 + 26, 62)), 20 * SS, fill=(255, 200, 40))


class Mascot:
    """Кэш кадров: тело × (глаза открыты/закрыты) × 6 степеней открытия рта."""

    def __init__(self, tint="pink", acc=None):
        global PINK_T, PINK_B, LINE
        PINK_T, PINK_B, LINE, dark = TINTS[tint]
        body = _body(dark)
        if acc in ("cap", "bow", "headphones"):
            _acc(body, acc)
        self.cache = {}
        for closed in (False, True):
            base = body.copy(); _eyes(base, closed)
            if acc == "glasses":
                _acc(base, acc)
            for m in range(6):
                im = base.copy(); _mouth(im, m / 5)
                self.cache[(closed, m)] = _down(im, (MW, MH))

    def frame(self, mouth, blink):
        return self.cache[(blink > 0.5, int(round(min(max(mouth, 0), 1) * 5)))]


# ---------------- персонажи-лёгкие для «Сколько лет твоим лёгким» ----------------
LUNG_KINDS = ["zombie", "granny", "dad", "teen", "baby"]


def make_lungs(kind, size=210):
    S = size * SS
    k = S / 260  # единица: макет 260x260, центр (130,140)
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    P = lambda x, y: ((130 + x) * k, (140 + y) * k)
    E = lambda x, y, rx, ry: (P(x - rx, y - ry), P(x + rx, y + ry))
    pal = {"zombie": ((165, 175, 150), (95, 105, 90), (40, 45, 35)),
           "granny": ((235, 190, 200), (195, 135, 155), (90, 40, 60)),
           "dad":    ((255, 170, 180), (225, 110, 135), (110, 30, 55)),
           "teen":   ((255, 175, 190), (240, 110, 150), (110, 25, 60)),
           "baby":   ((255, 205, 225), (255, 125, 175), (130, 30, 80))}[kind]
    top, bot, O = pal
    lobes = [(-50, 20, 62, 86), (50, 20, 62, 86)]
    # трахея
    d.rounded_rectangle((*P(-17, -112), *P(17, -30)), int(12 * k), fill=O)
    d.rounded_rectangle((*P(-11, -106), *P(11, -30)), int(8 * k), fill=_shade(top, 0.2))
    for yy in range(-98, -34, 14):
        d.line((*P(-11, yy), *P(11, yy)), fill=_shade(bot, -0.1), width=int(4 * k))
    for (x, y, rx, ry) in lobes:
        d.ellipse(E(x, y, rx + 8, ry + 8), fill=O)
    m = Image.new("L", (S, S), 0); dm = ImageDraw.Draw(m)
    for (x, y, rx, ry) in lobes:
        dm.ellipse(E(x, y, rx, ry), fill=255)
    _fill(img, m, top, bot, (140 - 70) / 260, (140 + 106) / 260)
    d = ImageDraw.Draw(img)
    # бронхи
    for sx in (-1, 1):
        d.line((*P(0, -32), *P(sx * 30, -8), *P(sx * 48, 30)), fill=_shade(bot, -0.12), width=int(6 * k), joint="curve")
    # блик
    g = Image.new("L", (S, S), 0); ImageDraw.Draw(g).ellipse(E(-62, -28, 22, 32), fill=140)
    img.alpha_composite(Image.merge("RGBA", [Image.new("L", (S, S), 255)] * 3 + [g.filter(ImageFilter.GaussianBlur(5 * k))]))
    d = ImageDraw.Draw(img)
    if kind == "zombie":  # пятна и шрам
        for (x, y, r) in [(-70, 50, 14), (60, 60, 18), (40, -10, 10)]:
            d.ellipse(E(x, y, r, r * 0.8), fill=(70, 80, 60))
        for i in range(4):
            d.line((*P(-20 + i * 12, 70), *P(-14 + i * 12, 84)), fill=O, width=int(4 * k))
    # лицо
    ey = 28
    dark = (40, 15, 30)
    if kind == "zombie":
        for sx in (-1, 1):
            d.ellipse(E(sx * 28, ey, 15, 15), fill=(255, 240, 200))
            d.ellipse(E(sx * 28, ey, 7, 7), fill=(220, 20, 20))
            d.line((*P(sx * 44, ey - 22), *P(sx * 14, ey - 12)), fill=dark, width=int(6 * k))
        d.line((*P(-24, 70), *P(24, 70)), fill=dark, width=int(6 * k))
    elif kind == "granny":
        for sx in (-1, 1):
            d.arc((*P(sx * 28 - 12, ey - 6), *P(sx * 28 + 12, ey + 10)), 200, 340, fill=dark, width=int(5 * k))
            d.ellipse(E(sx * 28, ey, 19, 19), outline=(60, 40, 30), width=int(4 * k))
        d.line((*P(-9, ey), *P(9, ey)), fill=(60, 40, 30), width=int(4 * k))
        d.arc((*P(-18, 52), *P(18, 74)), 20, 160, fill=dark, width=int(5 * k))
        # платок
        d.chord((*P(-118, -96), *P(118, 50)), 180, 360, fill=O)
        d.chord((*P(-110, -88), *P(110, 42)), 180, 360, fill=(230, 60, 70))
        for (x, y) in [(-70, -30), (-30, -60), (20, -62), (65, -35), (0, -20), (-90, -5), (90, -5)]:
            d.ellipse(E(x, y, 7, 7), fill=(255, 245, 230))
        d.polygon([P(70, -5), P(118, 30), P(90, 40)], fill=(230, 60, 70))
    elif kind == "dad":
        for sx in (-1, 1):
            d.ellipse(E(sx * 28, ey, 12, 14), fill=dark)
            d.ellipse(E(sx * 28 - 4, ey - 5, 4, 4), fill=(255, 255, 255))
            d.chord((*P(sx * 28 - 15, ey - 17), *P(sx * 28 + 15, ey + 13)), 180, 360, fill=_shade(top, -0.05))
        d.ellipse(E(-16, 58, 22, 10), fill=(110, 60, 30)); d.ellipse(E(16, 58, 22, 10), fill=(110, 60, 30))
        d.arc((*P(-14, 60), *P(14, 78)), 20, 160, fill=dark, width=int(5 * k))
    elif kind == "teen":
        for sx in (-1, 1):
            d.rounded_rectangle((*P(sx * 28 - 22, ey - 12), *P(sx * 28 + 22, ey + 12)), int(8 * k), fill=(25, 20, 35))
            d.line((*P(sx * 28 - 14, ey - 6), *P(sx * 28 - 2, ey - 6)), fill=(140, 200, 255), width=int(3 * k))
        d.line((*P(-6, ey - 4), *P(6, ey - 4)), fill=(25, 20, 35), width=int(5 * k))
        d.chord((*P(-26, 46), *P(26, 82)), 0, 180, fill=(120, 20, 50))
        d.rectangle((*P(-18, 64), *P(18, 70)), fill=(255, 255, 255))
        # кепка козырьком назад
        d.chord((*P(-82, -120), *P(82, -10)), 180, 360, fill=O)
        d.chord((*P(-76, -114), *P(76, -16)), 180, 360, fill=(60, 120, 240))
        d.rounded_rectangle((*P(-120, -72), *P(-60, -58)), int(6 * k), fill=O)
        d.rounded_rectangle((*P(-116, -69), *P(-62, -61)), int(4 * k), fill=(40, 90, 200))
    else:  # baby: блестящие глаза, корона, искры
        for sx in (-1, 1):
            d.ellipse(E(sx * 28, ey, 16, 19), fill=dark)
            d.ellipse(E(sx * 28 - 5, ey - 7, 6, 7), fill=(255, 255, 255))
            d.ellipse(E(sx * 28 + 6, ey + 7, 3, 3), fill=(255, 255, 255))
            d.ellipse(E(sx * 56, ey + 22, 12, 7), fill=(255, 120, 150))
        d.chord((*P(-20, 46), *P(20, 80)), 0, 180, fill=(150, 30, 60))
        d.chord((*P(-10, 62), *P(10, 79)), 0, 180, fill=(255, 120, 140))
        crown = [P(-46, -96), P(-46, -132), P(-24, -110), P(0, -140), P(24, -110), P(46, -132), P(46, -96)]
        d.polygon(crown, fill=O)
        crown2 = [P(-40, -100), P(-40, -124), P(-22, -104), P(0, -130), P(22, -104), P(40, -124), P(40, -100)]
        d.polygon(crown2, fill=(255, 205, 40))
        for x in (-24, 0, 24):
            d.ellipse(E(x, -108, 5, 5), fill=(255, 80, 120))
    out = _down(img, (size, size))
    if kind == "baby":
        glow = Image.new("RGBA", out.size, (255, 230, 120, 0))
        glow.putalpha(out.getchannel("A").filter(ImageFilter.GaussianBlur(10)).point(lambda v: min(255, int(v * 1.4))))
        glow.alpha_composite(out); out = glow
    return out
