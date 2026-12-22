# ./tools/synth/game_ui.py
"""Game-UI elements for the synthetic screens (tools/synth/screens.py):

    draw_icon_rows   rows and grids of UI icons (toolbars, sidebars, inventories): not text, and the
                     first trained detectors boxed them as if they were. Play/pause, gears, hearts,
                     stars, arrows, bells, magnifiers, faces..., on rounded buttons or bare.
    draw_hud         what games lay over the picture: heart gauges, button glyphs (A, ZR), a row of round
                     notes, a waveform. Not text either.
    fancy_style /    game-style lettering for titles, signs and buttons: gradient fills, thick
    draw_fancy_text  double outlines, drop shadows and bouncing letters. The plain synthetic text
                     never looked like a game logo, and the detectors missed those.
"""

import math

from PIL import Image, ImageDraw

from generate import ink_bbox, luminance, random_color


# --- icons ---------------------------------------------------------------------------------------

def _star(cx, cy, r, points=5, inner=0.45):
    out = []
    for k in range(points * 2):
        a = -math.pi / 2 + k * math.pi / points
        rr = r if k % 2 == 0 else r * inner
        out.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return out


def _icon(d, rng, x, y, s, col, back, kind=None):
    """One icon (`kind`, or any) in the s x s cell at (x, y)."""
    cx, cy, r = x + s / 2, y + s / 2, s * 0.38
    w = max(1, int(s / 10))
    kind = kind or rng.choice(["circle", "ring", "play", "ff", "pause", "stop", "heart", "star", "gear", "arrow", "plus",
                       "cross", "search", "menu", "bell", "home", "check", "dots", "face", "folder", "speaker", "diamond"])
    if kind == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    elif kind == "ring":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w + 1)
    elif kind == "play":
        d.polygon([(cx - r * 0.7, cy - r), (cx - r * 0.7, cy + r), (cx + r, cy)], fill=col)
    elif kind == "ff":
        for o in (-r * 0.9, 0):
            d.polygon([(cx + o, cy - r * 0.8), (cx + o, cy + r * 0.8), (cx + o + r * 0.9, cy)], fill=col)
    elif kind == "pause":
        d.rectangle([cx - r * 0.7, cy - r, cx - r * 0.2, cy + r], fill=col)
        d.rectangle([cx + r * 0.2, cy - r, cx + r * 0.7, cy + r], fill=col)
    elif kind == "stop":
        d.rectangle([cx - r * 0.8, cy - r * 0.8, cx + r * 0.8, cy + r * 0.8], fill=col)
    elif kind == "heart":
        d.ellipse([cx - r, cy - r * 0.8, cx, cy + r * 0.2], fill=col)
        d.ellipse([cx, cy - r * 0.8, cx + r, cy + r * 0.2], fill=col)
        d.polygon([(cx - r * 0.97, cy - r * 0.2), (cx + r * 0.97, cy - r * 0.2), (cx, cy + r)], fill=col)
    elif kind == "star":
        d.polygon(_star(cx, cy, r), fill=col)
    elif kind == "gear":
        for k in range(8):
            a = k * math.pi / 4
            d.line([cx, cy, cx + r * math.cos(a), cy + r * math.sin(a)], fill=col, width=max(2, int(s / 6)))
        d.ellipse([cx - r * 0.7, cy - r * 0.7, cx + r * 0.7, cy + r * 0.7], fill=col)
        d.ellipse([cx - r * 0.3, cy - r * 0.3, cx + r * 0.3, cy + r * 0.3], fill=back)
    elif kind == "arrow":
        a = rng.choice([0, math.pi / 2, math.pi, -math.pi / 2])
        pts = [(-1, -0.3), (0.1, -0.3), (0.1, -0.8), (1, 0), (0.1, 0.8), (0.1, 0.3), (-1, 0.3)]
        d.polygon([(cx + r * (px * math.cos(a) - py * math.sin(a)), cy + r * (px * math.sin(a) + py * math.cos(a)))
                   for px, py in pts], fill=col)
    elif kind == "plus":
        d.rectangle([cx - r, cy - r * 0.2, cx + r, cy + r * 0.2], fill=col)
        d.rectangle([cx - r * 0.2, cy - r, cx + r * 0.2, cy + r], fill=col)
    elif kind == "cross":
        d.line([cx - r, cy - r, cx + r, cy + r], fill=col, width=w + 1)
        d.line([cx - r, cy + r, cx + r, cy - r], fill=col, width=w + 1)
    elif kind == "search":
        d.ellipse([cx - r, cy - r, cx + r * 0.3, cy + r * 0.3], outline=col, width=w + 1)
        d.line([cx + r * 0.1, cy + r * 0.1, cx + r, cy + r], fill=col, width=w + 2)
    elif kind == "menu":
        for o in (-0.6, 0, 0.6):
            d.rectangle([cx - r, cy + r * o - w / 2 - 1, cx + r, cy + r * o + w / 2 + 1], fill=col)
    elif kind == "bell":
        d.chord([cx - r * 0.8, cy - r, cx + r * 0.8, cy + r * 0.9], 180, 360, fill=col)
        d.rectangle([cx - r * 0.8, cy - r * 0.05, cx + r * 0.8, cy + r * 0.6], fill=col)
        d.ellipse([cx - r * 0.25, cy + r * 0.6, cx + r * 0.25, cy + r], fill=col)
    elif kind == "home":
        d.polygon([(cx, cy - r), (cx + r, cy), (cx + r * 0.7, cy), (cx + r * 0.7, cy + r), (cx - r * 0.7, cy + r),
                   (cx - r * 0.7, cy), (cx - r, cy)], fill=col)
    elif kind == "check":
        d.line([cx - r, cy, cx - r * 0.2, cy + r * 0.8, cx + r, cy - r * 0.8], fill=col, width=w + 2)
    elif kind == "dots":
        for o in (-0.7, 0, 0.7):
            d.ellipse([cx + r * o - r * 0.2, cy - r * 0.2, cx + r * o + r * 0.2, cy + r * 0.2], fill=col)
    elif kind == "face":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        for o in (-0.35, 0.35):
            d.ellipse([cx + r * o - r * 0.12, cy - r * 0.35, cx + r * o + r * 0.12, cy - r * 0.05], fill=back)
        d.arc([cx - r * 0.5, cy - r * 0.2, cx + r * 0.5, cy + r * 0.5], 20, 160, fill=back, width=w)
    elif kind == "folder":
        d.rectangle([cx - r, cy - r * 0.5, cx + r, cy + r * 0.7], fill=col)
        d.rectangle([cx - r, cy - r * 0.8, cx - r * 0.1, cy - r * 0.5], fill=col)
    elif kind == "speaker":
        d.polygon([(cx - r, cy - r * 0.3), (cx - r * 0.4, cy - r * 0.3), (cx + r * 0.2, cy - r), (cx + r * 0.2, cy + r),
                   (cx - r * 0.4, cy + r * 0.3), (cx - r, cy + r * 0.3)], fill=col)
        d.arc([cx, cy - r * 0.6, cx + r, cy + r * 0.6], -60, 60, fill=col, width=w)
    else:  # diamond
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=col)


def draw_icon_rows(rng, img):
    """1-4 toolbars, sidebars or inventory grids of icons, anywhere on `img` (they are never labels)."""
    d = ImageDraw.Draw(img)
    W, H = img.size
    for _ in range(rng.randint(1, 4)):
        s = rng.randint(12, 56)
        gap = int(s * rng.uniform(0.1, 0.9))
        layout = rng.choice(["row", "row", "column", "grid"])
        cols, rows = {"row": (rng.randint(3, 14), 1), "column": (1, rng.randint(3, 10)),
                      "grid": (rng.randint(3, 8), rng.randint(2, 5))}[layout]
        bw, bh = cols * (s + gap), rows * (s + gap)
        if bw >= W or bh >= H:
            continue
        x0, y0 = rng.randint(0, W - bw), rng.randint(0, H - bh)
        buttons = rng.random() < 0.6
        back = random_color(rng, rng.random() < 0.5)
        col = random_color(rng, dark=luminance(back) > 128)
        mono = rng.random() < 0.6
        for i in range(rows):
            for j in range(cols):
                x, y = x0 + j * (s + gap), y0 + i * (s + gap)
                if buttons:
                    d.rounded_rectangle([x, y, x + s, y + s], radius=max(1, s // 5), fill=back,
                                        outline=col if rng.random() < 0.4 else None)
                _icon(d, rng, x, y, s, col if mono else random_color(rng, dark=luminance(back) > 128),
                      back if buttons else img.getpixel((min(W - 1, x), min(H - 1, y))))


BUTTON_GLYPHS = ["A", "B", "X", "Y", "L", "R", "ZL", "ZR", "L1", "R1", "L2", "R2", "LB", "RB", "LT", "RT", "+", "-"]


def _corner(rng, W, H, w, h):
    """A place for a w x h element: mostly near an edge of the screen, where games keep their HUD."""
    x, y = rng.randint(0, max(0, W - w)), rng.randint(0, max(0, H - h))
    if rng.random() < 0.7:
        m = int(0.12 * H)
        y = min(H - h, rng.randint(2, m + 2)) if rng.random() < 0.5 else max(0, H - h - rng.randint(2, m + 2))
    return x, y


def draw_hud(rng, img, font_at):
    """1-3 HUD elements anywhere on `img` (never labels). `font_at(size)` gives a font for the button glyphs."""
    d = ImageDraw.Draw(img)
    W, H = img.size
    for _ in range(rng.randint(1, 3)):
        kind = rng.choice(["gauge", "gauge", "glyphs", "glyphs", "notes", "wave"])
        s = rng.randint(12, 44)
        col = random_color(rng, dark=False)
        if kind == "gauge":  # hearts, stars or gems: full, half used up, or only an outline
            n, rows = rng.randint(3, 15), rng.choice([1, 1, 2])
            step = max(2, int(s * rng.uniform(0.8, 1.15)))
            if n * step >= W:
                continue
            shape = rng.choice(["heart", "heart", "star", "diamond", "circle"])
            col = rng.choice([(rng.randint(190, 255), rng.randint(0, 70), rng.randint(0, 80)), col])
            empty = random_color(rng, dark=True)
            full = rng.randint(0, n * rows)
            x0, y0 = _corner(rng, W, H, n * step, rows * step)
            border = rng.random() < 0.6
            for k in range(n * rows):
                x, y = x0 + (k % n) * step, y0 + (k // n) * step
                if border:
                    e = max(1, s // 10)
                    _icon(d, rng, x - e, y - e, s + 2 * e, (255, 255, 255) if rng.random() < 0.02 else (20, 20, 20), empty, shape)
                _icon(d, rng, x, y, s, col if k < full else empty, empty, shape)
        elif kind == "glyphs":  # a controller button: its letter is part of the picture
            for _ in range(rng.randint(1, 4)):
                t = rng.choice(BUTTON_GLYPHS)
                w = s if len(t) == 1 else int(s * rng.uniform(1.2, 1.7))
                x, y = _corner(rng, W, H, w, s)
                back = random_color(rng, rng.random() < 0.6)
                ink = random_color(rng, dark=luminance(back) > 128)
                outline = ink if rng.random() < 0.6 else None
                d.rounded_rectangle([x, y, x + w, y + s], radius=s // 2 if rng.random() < 0.7 else s // 4, fill=back,
                                    outline=outline, width=max(1, s // 14))
                d.text((x + w / 2, y + s / 2), t, font=font_at(max(7, int(s * 0.62))), fill=ink, anchor="mm")
        elif kind == "notes":  # a rhythm game's track
            s = rng.randint(20, 70)
            y = rng.randint(0, max(0, H - s))
            if rng.random() < 0.6:
                d.rectangle([0, y - s // 4, W, y + s + s // 4], fill=random_color(rng, True))
            x = rng.randint(0, s * 3)
            while x < W - s:
                fill = rng.choice([(240, 80, 50), (90, 190, 200), (245, 180, 30), col])
                d.ellipse([x, y, x + s, y + s], fill=fill, outline=(250, 250, 240), width=max(1, s // 9))
                if rng.random() < 0.5:
                    _icon(d, rng, x + s * 0.15, y + s * 0.15, s * 0.7, fill, (30, 20, 20), "face")
                x += int(s * rng.choice([1.05, 1.5, 2.0, 3.0]))
        else:  # a waveform or an equalizer: uneven strokes, about a line of text high
            n, w = rng.randint(12, 90), rng.randint(1, 4)
            pitch = w + rng.randint(1, 4)
            if n * pitch >= W:
                continue
            x0, y0 = _corner(rng, W, H, n * pitch, s)
            centred = rng.random() < 0.6
            for k in range(n):
                h = max(1, s * rng.random() ** 1.5)
                top = y0 + (s - h) / 2 if centred else y0 + s - h
                d.rectangle([x0 + k * pitch, top, x0 + k * pitch + w - 1, top + h], fill=col)


# --- stylized text -------------------------------------------------------------------------------

def fancy_style(rng, size):
    """Lettering for a title, sign or button: fill (one colour or a vertical gradient), an outline,
    sometimes a second thicker outline, a drop shadow, and letters bouncing up and down."""
    dark = rng.random() < 0.3
    c1 = random_color(rng, dark)
    return {
        "fill": (c1, random_color(rng, dark) if rng.random() < 0.6 else c1),
        "stroke": rng.randint(1, max(1, size // 10)),
        "stroke_color": random_color(rng, not dark),
        "outer": rng.choice([0, 0, rng.randint(1, max(1, size // 8))]),
        "outer_color": random_color(rng, rng.random() < 0.5),
        "shadow": (rng.randint(1, max(1, size // 10)), rng.randint(1, max(1, size // 8))) if rng.random() < 0.5 else None,
        "bounce": size * rng.uniform(0.05, 0.18) if rng.random() < 0.35 else 0.0,
    }


def _gradient(w, h, c1, c2):
    g = Image.linear_gradient("L").resize((max(1, w), max(1, h)))
    return Image.composite(Image.new("RGB", g.size, c2), Image.new("RGB", g.size, c1), g)


def draw_fancy_char(img, font, ch, xy, style):
    """Draws one character in `style` at the draw origin `xy`; returns its ink box (outlines and
    shadow included)."""
    d = ImageDraw.Draw(img)
    x, y = int(round(xy[0])), int(round(xy[1]))  # fractional positions give fractional boxes (bouncing letters)
    st, outer = style["stroke"], style["outer"]
    if style["shadow"]:
        dx, dy = style["shadow"]
        d.text((x + dx, y + dy), ch, font=font, fill=(0, 0, 0), stroke_width=st + outer, stroke_fill=(0, 0, 0))
    if outer:
        d.text((x, y), ch, font=font, fill=style["outer_color"], stroke_width=st + outer, stroke_fill=style["outer_color"])
    d.text((x, y), ch, font=font, fill=style["stroke_color"], stroke_width=st, stroke_fill=style["stroke_color"])
    bb = d.textbbox((x, y), ch, font=font)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    if w > 0 and h > 0:  # the fill, as a gradient through the glyph's own mask
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).text((x - bb[0], y - bb[1]), ch, font=font, fill=255)
        img.paste(_gradient(w, h, *style["fill"]), (bb[0], bb[1]), mask)
    ib = ink_bbox(font, ch)
    if ib is None:
        return None
    m = st + outer
    box = [x + ib[0] - m, y + ib[1] - m, x + ib[2] + m, y + ib[3] + m]
    if style["shadow"]:
        box[2] += max(0, style["shadow"][0])
        box[3] += max(0, style["shadow"][1])
    return box
