"""Editing a cutout must leave all document requirements at their main (23db103) values."""
import json
from pathlib import Path

from approvavisa_engine.core.spec_registry import JSONSpecRegistry

# Added after the snapshot. Everything in the snapshot must still match it, in the same order.
ADDED = {("IE", "Passport (head to chest)")}


def test_every_document_matches_main():
    # Keep the snapshot independent of Git so the test also runs in a shallow checkout.
    expected = json.loads(Path(__file__).with_name("documents_23db103.json").read_text(encoding="utf-8"))
    actual = [
        dict(country=c.code, document=d.type, widthMm=d.width, heightMm=d.height, unit=d.unit,
             dpi=d.dpi, digitalWidthPx=d.digital_width_px, digitalHeightPx=d.digital_height_px,
             headSizePercent=d.head_size_percent, bgColor=d.bg_color, maxFileSize=d.max_file_size,
             maxFileSizeBytes=d.max_file_size_bytes, minFileSizeBytes=d.min_file_size_bytes,
             faceHeightRatioMin=d.face_height_ratio_min, faceHeightRatioMax=d.face_height_ratio_max)
        for c in JSONSpecRegistry().get_all()
        for d in c.documents
        if (c.code, d.type) not in ADDED
    ]
    assert len(actual) == len(expected)
    for current, frozen in zip(actual, expected):
        assert current == frozen, (current["country"], current["document"])
