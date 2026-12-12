"""Вариации оформления: палитра фона, элементы на фоне, их анимация, наряд маскота, трек.

Стиль = dict, например:
  {"palette": "ocean", "elements": "stars", "anim": "diag", "mascot": {"tint": "mint", "acc": "cap"}, "music": "t2_funky"}
"""
import math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920

# top, mid, bottom, цвет боке
PALETTES = {
    "candy":  ((58, 18, 98), (140, 35, 120), (230, 80, 90), (255, 200, 230)),
    "ocean":  ((10, 30, 90), (20, 90, 170), (40, 190, 210), (180, 240, 255)),
    "sunset": ((120, 30, 60), (230, 90, 50), (255, 190, 60), (255, 230, 170)),
    "jungle": ((10, 70, 50), (40, 150, 80), (170, 220, 70), (220, 255, 180)),
    "night":  ((12, 8, 40), (50, 20, 110), (110, 40, 170), (160, 120, 255)),
}

PRESETS = {
    "candy":  {"palette": "candy",  "elements": "qmarks",  "anim": "up",    "mascot": {"tint": "pink", "acc": None},      "music": "t1_ukulele"},
    "ocean":  {"palette": "ocean",  "elements": "bubbles", "anim": "float", "mascot": {"tint": "pink", "acc": "glasses"}, "music": "t2_funky"},
    "sunset": {"palette": "sunset", "elements": "rays",    "anim": "spin",  "mascot": {"tint": "pink", "acc": "cap"},     "music": "t3_edm"},
    "jungle": {"palette": "jungle", "elements": "stars",   "anim": "diag",  "mascot": {"tint": "mint", "acc": "bow"},     "music": "t4_cartoon"},
    "night":  {"palette": "night",  "elements": "confetti","anim": "up",    "mascot": {"tint": "blue", "acc": "headphones"}, "music": "t5_gameshow"},
}


def make_base(pal, seed=3):
    rnd = random.Random(seed)
    top, mid, bot, bk = [np.array(c, np.float32) for c in PALETTES[pal]]
    k = np.linspace(0, 1, H)[:, None]
    g = np.where(k < 0.55, top + (mid - top) * (k / 0.55), mid + (bot - mid) * ((k - 0.55) / 0.45))
    bg = Image.fromarray(np.broadcast_to(g.reshape(H, 1, 3), (H, W, 3)).astype(np.uint8)).convert("RGBA")
    bok = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(bok)
    for _ in range(26):
        x, y, r = rnd.randint(0, W), rnd.randint(300, H), rnd.randint(40, 120)
        d.ellipse((x - r, y - r, x + r, y + r), fill=tuple(int(c) for c in bk) + (rnd.randint(18, 45),))
    return Image.alpha_composite(bg, bok.filter(ImageFilter.GaussianBlur(14)))


def _star(d, cx, cy, r, fill):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def make_elements(kind, font_path, seed=5):
    """Тайл 2W x 2H (бесшовный при прокрутке) или лучи для вращения."""
    rnd = random.Random(seed)
    if kind == "rays":
        S = 2600
        lay = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        c = S / 2
        for i in range(18):
            a0 = i * 2 * math.pi / 18; a1 = a0 + math.pi / 18
            d.polygon([(c, c), (c + S * math.cos(a0), c + S * math.sin(a0)), (c + S * math.cos(a1), c + S * math.sin(a1))], fill=(255, 255, 255, 26))
        return lay
    tw, th = W, H
    tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0)); d = ImageDraw.Draw(tile)
    n = {"qmarks": 35, "stars": 30, "bubbles": 28, "confetti": 90}[kind]
    for _ in range(n):
        x, y = rnd.randint(0, tw), rnd.randint(0, th)
        for ox in (-tw, 0, tw):  # рисуем с переносом, чтобы тайл был бесшовным
            for oy in (-th, 0, th):
                X, Y = x + ox, y + oy
                if kind == "qmarks":
                    pass
                elif kind == "stars":
                    _star(d, X, Y, random.Random(x * 7 + y).randint(18, 46), (255, 255, 255, 38))
                elif kind == "bubbles":
                    r = random.Random(x * 3 + y).randint(14, 60)
                    d.ellipse((X - r, Y - r, X + r, Y + r), outline=(255, 255, 255, 60), width=4)
                    d.ellipse((X - r * 0.5, Y - r * 0.6, X - r * 0.15, Y - r * 0.3), fill=(255, 255, 255, 70))
                elif kind == "confetti":
                    rr = random.Random(x * 5 + y)
                    col = rr.choice([(255, 220, 60), (90, 220, 255), (255, 110, 180), (120, 255, 140)]) + (110,)
                    a = rr.uniform(0, math.pi)
                    L, w2 = rr.randint(10, 22), 5
                    d.polygon([(X - L * math.cos(a) - w2 * math.sin(a), Y - L * math.sin(a) + w2 * math.cos(a)),
                               (X + L * math.cos(a) - w2 * math.sin(a), Y + L * math.sin(a) + w2 * math.cos(a)),
                               (X + L * math.cos(a) + w2 * math.sin(a), Y + L * math.sin(a) - w2 * math.cos(a)),
                               (X - L * math.cos(a) + w2 * math.sin(a), Y - L * math.sin(a) - w2 * math.cos(a))], fill=col)
        if kind == "qmarks":
            f = ImageFont.truetype(font_path, rnd.randint(50, 120)); f.set_variation_by_axes([900])
            for ox in (-tw, 0, tw):
                for oy in (-th, 0, th):
                    d.text((x + ox, y + oy), "?", font=f, fill=(255, 255, 255, random.Random(x).randint(14, 34)))
    tile = tile.filter(ImageFilter.GaussianBlur(1.0))
    big = Image.new("RGBA", (tw * 2, th * 2))
    for i in range(2):
        for j in range(2):
            big.paste(tile, (i * tw, j * th))
    return big


class Background:
    def __init__(self, style, font_path):
        self.base = make_base(style["palette"])
        self.kind = style["elements"]; self.anim = style["anim"]
        self.el = make_elements(self.kind, font_path)

    def frame(self, t):
        img = self.base.copy()
        if self.kind == "rays":
            r = self.el.rotate(t * 12, resample=Image.BILINEAR)
            c = r.width // 2
            img.alpha_composite(r.crop((c - W // 2, c - H // 2 + 250, c + W // 2, c + H // 2 + 250)))
            return img
        if self.anim == "up":
            x, y = 0, (t * 40) % H
        elif self.anim == "diag":
            x, y = (t * 30) % W, (t * 45) % H
        else:  # float: мягкое покачивание
            x, y = (W / 2 + math.sin(t * 0.9) * 40) % W, (H / 2 + t * 18 + math.cos(t * 1.3) * 30) % H
        img.alpha_composite(self.el.crop((int(x), int(y), int(x) + W, int(y) + H)))
        return img
