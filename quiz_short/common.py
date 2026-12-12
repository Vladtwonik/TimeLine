"""Общие функции для шаблонов: глянцевый текст, анимации, субтитры."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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

class Subs:
    """Прыгающие глянцевые субтитры по 2 слова."""
    def __init__(self, subs, fnt, hl, y=1170, W=1080):
        self.subs, self.fnt, self.hl, self.y, self.W = subs, fnt, hl, y, W
        self.cache = {}

    def word_layer(self, w, col):
        key = (w, col)
        if key not in self.cache:
            lay, fa = make_glossy(w, self.fnt, col)
            yy, xx = np.mgrid[0:lay.height, 0:lay.width]
            self.cache[key] = (lay, fa, xx + 0.6 * yy)
        return self.cache[key]

    def draw(self, img, t):
        cur = None
        for s in self.subs:
            if s["s"] - 0.02 <= t < s["e"] + 0.25: cur = s
            if s["s"] > t: break
        if not cur: return
        line = [s for s in self.subs if s["line"] == cur["line"]]
        c0 = (cur["i"] // 2) * 2
        chunk = line[c0:c0 + 2]
        k = ease_back((t - chunk[0]["s"]) / 0.22)
        gap = 26
        lays = []
        for s in chunk:
            active = s is cur
            col = self.hl[(cur["line"] + s["i"]) % len(self.hl)] if active else (255, 255, 255)
            pk = ease_back((t - s["s"]) / 0.16) if active else 1.0
            sc = k * ((1.0 + 0.16 * pk) if active else 0.95)
            ent = self.word_layer(s["w"], col)
            lays.append((with_shine(ent, t, s["i"] * 0.25 + cur["line"] * 0.5), sc, s["i"]))
        total = sum(l.width * sc - 46 * sc for l, sc, _ in lays) + gap * (len(lays) - 1)
        fit = min(1.0, (self.W - 140) / max(total, 1))
        lays = [(l, sc * fit, wi) for l, sc, wi in lays]
        total = total * fit
        sway = math.sin(t * 2.3) * 14
        x = self.W / 2 - total / 2 + sway; y = self.y
        for lay, sc, wi in lays:
            ww = (lay.width - 46) * sc
            ang = math.sin(t * 3.4 + wi * 1.9) * 7          # качание из стороны в сторону
            dy = math.sin(t * 5.2 + wi * 1.3) * 12          # подпрыгивание
            L = lay.resize((max(1, int(lay.width * sc)), max(1, int(lay.height * sc))), Image.BICUBIC)
            L = L.rotate(ang, resample=Image.BICUBIC, expand=True)
            img.alpha_composite(L, (int(x + ww / 2 - L.width / 2), int(y + dy - L.height / 2)))
            x += ww + gap

