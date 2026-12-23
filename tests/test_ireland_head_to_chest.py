"""Ireland, head to chest: a second Irish passport format, used by passportphotocheck.uk only.

Source checked 23 Dec 2026: https://www.ireland.ie/en/dfa/passports/photo-guidelines/ asks for a picture "from head to
mid torso", with space between the head and shoulders and the edge. It gives no head size, so the range comes from its
own example pictures (crown to chin, share of the height): accepted 42, 43, 50 and 51 %, "too far away" 31 %,
"too close in" 74 %. The eyes sit 28-44 % from the top in the accepted ones.
The older ("IE", "Passport") format aims at 75 %. It stays as it is because the live sites sell it.
"""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from approvavisa_engine.core.photo_processor import StandardPhotoProcessor

TYPE = "Passport (head to chest)"
BACKDROP = 244


def _person(height=1600, width=1200, crown=300, chin=700):
    """A head (grey 30) on a body (grey 90) that reaches the bottom edge, in front of the document's backdrop."""
    image = np.full((height, width, 3), BACKDROP, dtype=np.uint8)
    half = (chin - crown) * 3 // 8
    image[chin:, max(0, 600 - 3 * half):600 + 3 * half] = 90
    image[crown:chin + 1, 600 - half:600 + half] = 30
    mask = (image[:, :, 0] < BACKDROP).astype(np.uint8)
    face, crown_detector = Mock(), Mock()
    face.analyze.return_value = SimpleNamespace(detected=True, face_x=600 - half, face_w=2 * half, face_h=chin - crown,
        forehead_top=(600, crown + 40), chin=(600, chin), eye_midpoint=(600, crown + (chin - crown) // 2))
    crown_detector.detect_crown.return_value = SimpleNamespace(detected=True, crown_y=crown, subject_mask=mask)
    return image, StandardPhotoProcessor(face, crown_detector, Mock())


def _measure(photo):
    grey = photo[:, :, 0].astype(int)
    head = np.flatnonzero((grey < 60).any(axis=1))
    return head[0] / len(grey), (head[-1] - head[0]) / len(grey), (grey[-1] < 200).any()


def test_only_the_new_format_uses_the_new_settings(spec_registry):
    users = [(c.code, d.type) for c in spec_registry.get_all() for d in c.documents
             if d.eye_line_from_top is not None or d.fit_source_frame]
    assert users == [("IE", TYPE)]


def test_the_format_the_live_sites_sell_is_untouched(spec_registry):
    old = spec_registry.get_document_spec("IE", "Passport")
    assert (old.type, old.head_size_percent, old.eye_height_min, old.eye_height_max) == ("Passport", "70-80%", 0.5, 0.7)
    # An unknown type falls back to a country's first document, so the new one must not come first.
    assert spec_registry.get_by_code("IE").documents[0].type == "Passport"


def test_head_and_chest_match_the_official_examples(spec_registry):
    image, processor = _person()
    result = processor.process(image, spec_registry.get_document_spec("IE", TYPE), remove_background=False, output_dpi=300,
                               allow_background_padding=True)
    assert result["success"], result.get("message")
    assert result["processed_image"].shape[:2] == (951, 715)
    for photo in (result["processed_image"], result["print_photo"]):
        top, head, body_reaches_edge = _measure(photo)
        assert 0.42 <= head <= 0.51
        assert 0.07 <= top <= 0.17
        assert body_reaches_edge


@pytest.mark.parametrize("height", [1000, 700, 600])
def test_a_picture_taken_too_close_is_not_padded_around_the_body(spec_registry, height):
    # The head is 400 of 1000, 700 or 600 px: 40, 57 and 67 % even when the whole picture is used.
    image, processor = _person(height=height, crown=60, chin=460)
    spec = spec_registry.get_document_spec("IE", TYPE)
    result = processor.process(image, spec, remove_background=False, output_dpi=300, allow_background_padding=True)
    assert result["success"], result.get("message")
    _top, head, body_reaches_edge = _measure(result["processed_image"])
    assert body_reaches_edge, "backdrop was painted below a cut-off body"
    # The real head size comes out, so the head-size check can say that the picture was taken too close.
    assert head == pytest.approx(max(0.47, 400 / height), abs=0.02)
