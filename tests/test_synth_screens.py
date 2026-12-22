# ./tests/test_synth_screens.py
import random

from game_ui import draw_hud
from PIL import Image, ImageFont
from screens import _spaced_row, latin_lines, short_text


class _Font:
    """Stand-in for a PIL font: every character is 10 px wide."""

    def getlength(self, text):
        return 10.0 * len(text)


def test_spaced_row_splits_at_spaces_and_keeps_items_apart():
    row = _spaced_row(random.Random(0), _Font(), 10, "はい　いいえ　戻る", 1000, min_gap=2.0)
    assert [t for t, _, _ in row] == ["はい", "いいえ", "戻る"]
    for (t, dx, icon), (_, nx, _) in zip(row, row[1:]):
        assert icon is None
        assert nx - (dx + 10 * len(t)) >= 2.0 * 10 - 1


def test_icon_rows_put_an_icon_just_before_each_item():
    for seed in range(50):
        row = _spaced_row(random.Random(seed), _Font(), 10, "AUTO SKIP LOG", 1000, min_gap=2.0, icons=True)
        assert row is not None
        prev_end = None
        for t, dx, icon in row:
            assert icon is not None
            assert icon + 10 <= dx <= icon + 10 + 0.35 * 10 + 1  # the icon cell, then a small gap
            if prev_end is not None:
                assert 0.3 * 10 - 1 <= icon - prev_end <= 1.5 * 10 + 1  # closer than plain spaced items
            prev_end = dx + 10 * len(t)


def test_rows_that_dont_fit_are_cut_or_dropped():
    assert _spaced_row(random.Random(0), _Font(), 10, "ああああ いいいい", 50) is None
    row = _spaced_row(random.Random(0), _Font(), 10, "あ い う え お か", 120, min_gap=1.5)
    assert all(dx + 10 <= 120 for _, dx, _ in row)


def test_short_text_is_a_few_characters_and_often_an_ellipsis():
    out = [short_text(random.Random(seed), "今日はいい天気ですね") for seed in range(300)]
    assert all(1 <= len(t) <= 12 for t in out)
    assert sum("…" in t or "・・・" in t or "..." in t for t in out) > 60
    assert "今" in out


def test_hud_draws_something_on_every_size_of_screen():
    for seed in range(40):
        size = random.Random(seed).choice([(640, 360), (800, 600), (1920, 1080)])
        img = Image.new("RGB", size, (40, 60, 80))
        for k in range(4):  # an element too wide for the screen is left out
            draw_hud(random.Random(seed * 10 + k), img, lambda s: ImageFont.load_default(size=s))
        assert len(img.getcolors(maxcolors=1 << 24)) > 1


def test_latin_lines_fit_and_most_hold_several_words():
    lines = [t for seed in range(60) for t in latin_lines(random.Random(seed), _Font(), 900)]
    assert all(0 < len(t) * 10 <= 900 for t in lines)
    assert sum(t.count(" ") >= 3 for t in lines) > len(lines) / 2
