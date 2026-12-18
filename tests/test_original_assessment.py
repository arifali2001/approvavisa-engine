"""The upload's own audit travels next to the prepared photo's audit (Dec 2026).

Free checkers show the visitor what is wrong with the photo they chose. The top-level checks describe
the prepared photo, so the original must stay available, separately labelled, from the same upload.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from approvavisa_engine.api.deps import get_crown_detector, get_face_analyzer, get_preview_generator, get_processor, get_validator
from approvavisa_engine.api.v1.validate import ValidateRequest, validate_photo
from approvavisa_engine.core.image_utils import encode_image_base64
from approvavisa_engine.core.spec_registry import JSONSpecRegistry

FIXTURE = Path(__file__).parent / "fixtures/white-background-portrait.jpg"


async def _validate(image, editing_mode, country_code="US"):
    return await validate_photo(
        ValidateRequest(image=encode_image_base64(image), country_code=country_code, editing_mode=editing_mode),
        registry=JSONSpecRegistry(), validator=get_validator(), processor=get_processor(),
        preview_gen=get_preview_generator(), face_analyzer=get_face_analyzer(), crown_detector=get_crown_detector(), _="test")


def _checks(checks):
    return {c.id: c for c in checks}


@pytest.mark.asyncio
async def test_editing_keeps_the_uploads_failed_background_next_to_the_prepared_pass():
    photo = cv2.imread(str(FIXTURE))
    photo[np.all(photo > 235, axis=2)] = (80, 120, 160)  # a coloured wall behind the person
    result = await _validate(photo, editing_mode=True)

    assert result.processingReady, "the prepared photo must still be offered"
    original = result.originalAssessment
    assert original is not None
    assert not original.compliant
    assert not _checks(original.checks)["bg_uniformity"].passed, "the visitor's own background failed"
    assert _checks(result.checks)["bg_uniformity"].passed, "the prepared photo's background passes"
    # Same rules, same check list: the two results line up check by check.
    assert set(_checks(original.checks)) == set(_checks(result.checks))


@pytest.mark.asyncio
async def test_editing_keeps_the_uploads_small_head_next_to_the_cropped_pass():
    photo = cv2.imread(str(FIXTURE))
    height, width = photo.shape[:2]
    # Far away from the camera: the same portrait on a much larger white canvas.
    padded = cv2.copyMakeBorder(photo, height, height, width, width, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    result = await _validate(padded, editing_mode=True)

    original = result.originalAssessment
    assert original is not None
    assert not _checks(original.checks)["head_ratio"].passed, "the upload's head is too small"
    if result.processingReady:
        assert _checks(result.checks)["head_ratio"].passed, "the crop fixes head size"


@pytest.mark.asyncio
async def test_the_snapshot_cannot_change_when_the_response_is_edited_later():
    photo = cv2.imread(str(FIXTURE))
    photo[np.all(photo > 235, axis=2)] = (80, 120, 160)
    result = await _validate(photo, editing_mode=True)
    before = [(c.id, c.passed, c.measured) for c in result.originalAssessment.checks]
    for check in result.checks:
        check.passed = not check.passed
    assert [(c.id, c.passed, c.measured) for c in result.originalAssessment.checks] == before


@pytest.mark.asyncio
async def test_an_upload_without_a_face_reports_that_on_the_original():
    blank = np.full((800, 800, 3), 255, dtype=np.uint8)
    result = await _validate(blank, editing_mode=True)

    assert not result.processingReady
    original = result.originalAssessment
    assert original is not None and not original.compliant
    assert not _checks(original.checks)["face_detection"].passed


@pytest.mark.asyncio
async def test_the_standard_path_also_returns_the_uploads_audit():
    photo = cv2.imread(str(FIXTURE))
    result = await _validate(photo, editing_mode=False)

    original = result.originalAssessment
    assert original is not None
    assert {c.id for c in original.checks} == {c.id for c in result.checks}
    assert original.metrics is not None


def test_existing_clients_see_the_same_fields_plus_one():
    from approvavisa_engine.models.validation import ValidationResult
    fields = set(ValidationResult.model_fields)
    assert "originalAssessment" in fields
    assert ValidationResult.model_fields["originalAssessment"].default is None, "optional, so older payloads still validate"


def test_a_partial_validator_result_leaves_the_field_empty_instead_of_failing():
    from types import SimpleNamespace
    from approvavisa_engine.api.v1.validate import _snapshot_original
    assert _snapshot_original(SimpleNamespace(compliant=True, retakeCoaching=[])) is None
