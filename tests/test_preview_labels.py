"""Preview labels must be drawable by Pillow's built-in fallback font.

The Docker image has no Arial, so the preview falls back to ImageFont.load_default() (Aileron). It
has no glyph for "×" or "–" and drew an empty box: every preview read "51▯51 mm (2▯2 inches)".
"""
import json
from pathlib import Path

from PIL import ImageFont

from approvavisa_engine.core.preview import drawable_label

COUNTRIES = Path(__file__).resolve().parents[1] / "src" / "approvavisa_engine" / "data" / "countries.json"


def _missing_glyphs(text: str) -> set[str]:
    font = ImageFont.load_default()
    box = bytes(font.getmask("一"))  # a glyph Aileron certainly lacks: what "missing" looks like
    return {c for c in set(text) if not c.isspace() and bytes(font.getmask(c)) == box}


def _size_labels() -> set[str]:
    labels: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "widthInches" and isinstance(value, str) and value:
                    labels.add(value)
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(COUNTRIES.read_text(encoding="utf-8")))
    return labels


def test_symbols_become_plain_ascii():
    assert drawable_label("51×51 mm (2×2 inches)") == "51x51 mm (2x2 inches)"
    assert drawable_label("Kopf 32 mm (28–36 mm)") == "Kopf 32 mm (28-36 mm)"
    assert drawable_label("≤ 500 KB — ≥ 600 dpi") == "<= 500 KB - >= 600 dpi"
    assert drawable_label("1.21in (1.00-1.39in)") == "1.21in (1.00-1.39in)"


def test_the_fallback_font_really_lacks_the_symbols():
    # Guards the premise: if a Pillow update adds these glyphs, this test says so.
    assert _missing_glyphs("×–") == {"×", "–"}


def test_every_size_label_in_the_data_is_drawable():
    labels = _size_labels()
    assert labels, "no widthInches labels found"
    bad = {label: _missing_glyphs(drawable_label(label)) for label in labels}
    assert {label: chars for label, chars in bad.items() if chars} == {}
