"""Synthetic cutouts only. The two models can disagree even on an opaque shoulder."""
import cv2
import numpy as np
import pytest

from approvavisa_engine.core.background import RembgBackgroundEngine


@pytest.fixture
def scene(monkeypatch):
    import rembg

    engine = RembgBackgroundEngine()
    wall = (190, 204, 211)
    image = np.full((400, 320, 3), wall, np.uint8)
    isnet = np.zeros(image.shape[:2], np.uint8)
    masks = np.zeros((6, *isnet.shape), np.float32)
    face = np.s_[60:300, 96:224]
    image[face] = (28, 32, 36)
    isnet[face] = 255
    masks[3][face] = 1

    def cut(target=(244, 244, 244)):
        masks[0] = 1 - masks[1:].sum(axis=0)
        result = engine.remove_background(image, target)
        assert result.success, result.errors
        return result

    monkeypatch.setattr(engine, "_get_session", lambda: object())
    monkeypatch.setattr(rembg, "remove", lambda *a, **kw: isnet)
    monkeypatch.setattr(engine, "_portrait_confidence", lambda im: tuple(masks))
    return image, isnet, masks, cut


def test_frizz_keeps_strands_and_clears_gaps(scene):
    image, isnet, masks, cut = scene
    masks[1, 92:184, 68:96] = .52
    isnet[92:184, 68:96] = 65
    image[96:184:6, 70:96] = (35, 38, 42)
    r = cut()
    assert r.alpha[96:184:6, 73:93].mean() > 145
    assert np.abs(r.image[99:184:6, 73:93].astype(float) - 244).mean() < 2


@pytest.mark.parametrize("busy", [False, True])
def test_missing_jacket_reaches_both_frame_edges(scene, busy):
    image, _, masks, cut = scene
    if busy:
        image[:300, :85] = np.random.default_rng(3).integers(0, 256, (300, 85, 3))
    image[300:] = (36, 64, 57)
    masks[4, 300:] = .95
    result = cut()
    assert np.all(result.alpha[330:, [0, -1]] == 255)
    assert np.array_equal(result.image[330:], image[330:])


def test_background_object_and_separate_person_are_not_kept(scene):
    image, isnet, masks, cut = scene
    image[50:240, :45] = (25, 31, 45)
    isnet[50:240, :45] = 255
    masks[3, 120:220, 4:40] = .95
    result = cut()
    assert not result.alpha[50:240, :45].any()
    assert (result.image[50:240, :45] == 244).all()


def test_cast_shadow_and_nonwhite_rgb_target(scene):
    image, isnet, _, cut = scene
    image[85:290, 224:278] = (142, 153, 158)
    isnet[85:290, 224:278] = 75
    result = cut((90, 135, 203))
    assert (result.image[100:275, 230:270] == [203, 135, 90]).all()
    assert (result.image[:40] == [203, 135, 90]).all()


def test_low_contrast_clothing_uses_person_mask(scene):
    image, _, masks, cut = scene
    image[300:] = (191, 206, 211)
    masks[4, 300:] = .97
    r = cut((90, 135, 203))
    assert np.array_equal(r.image[340:], image[340:])


@pytest.mark.parametrize("category", [1, 2, 3, 5])
def test_connected_hair_skin_face_and_headwear_can_override_isnet(scene, category):
    image, _, masks, cut = scene
    image[20:60, 96:224] = (28, 32, 36)
    masks[category, 20:60, 96:224] = .99
    assert cut().alpha[35, 160] > 240


def test_wall_can_have_a_nonzero_person_probability_floor(scene):
    image, isnet, masks, cut = scene
    masks[1:, :60] = .017
    masks[1:, :, :96] = .017
    masks[1:, :, 224:] = .017
    masks[1:, 300:] = .017
    isnet[100:160, 80:96] = 60
    image[110:150:5, 82:96] = (25, 29, 39)
    assert cut().alpha[120, 89] > 160


def test_cache_only_invalidates_replaced_photos(monkeypatch):
    from approvavisa_engine.core import prepared_cache
    from approvavisa_engine.core.spec_registry import JSONSpecRegistry

    image = np.zeros((3, 3, 3), np.uint8)
    spec = JSONSpecRegistry().get_document_spec("IN", "Passport")
    preserved = spec.model_copy(update={"preserve_original": True,
                                        "allow_background_replacement": False})

    def keys():
        return [prepared_cache.make_key(image, doc, remove_background=replace)
                for doc, replace in [(spec, True), (preserved, True), (spec, False)]]

    current = keys()
    monkeypatch.setattr(prepared_cache, "MATTE_VERSION", b"")
    old = keys()
    assert current[0] != old[0]
    assert current[1:] == old[1:]


@pytest.mark.parametrize("saliency", [0, 255])
def test_dark_ponytail_missed_by_person_model_is_not_sampled_as_wall(scene, saliency):
    image, isnet, _, cut = scene
    image[190:295, 77:96] = (21, 23, 26)
    isnet[190:295, 77:96] = saliency
    result = cut()
    assert result.alpha[205:280, 80:94].min() == 255
    assert (result.image[205:280, 65:72] == 244).all()


def test_skin_toned_wall_does_not_punch_holes_in_ears(scene):
    image, isnet, masks, cut = scene
    image[isnet == 0] = (60, 100, 210)
    image[145:194, 80:96] = (72, 118, 204)
    isnet[145:194, 80:96] = 255
    masks[3, 145:194, 80:96] = .95
    assert cut().alpha[153:184, 85:94].min() > 245
