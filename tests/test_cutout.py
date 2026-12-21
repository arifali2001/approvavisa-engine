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


@pytest.fixture
def patterned(scene):
    """Hair (class 1) from the face to the right frame edge on a brick-like wall; ISNet finds it only half opaque."""
    image, isnet, masks, cut = scene
    rng = np.random.default_rng(7)
    wall = isnet == 0
    image[wall] = np.kron(rng.integers(40, 220, (40, 32, 3)), np.ones((10, 10, 1), int)).astype(np.uint8)[wall]
    hair = np.s_[70:290, 224:316]
    image[hair] = (30, 38, 46)
    isnet[hair] = 110
    masks[1][hair] = .91  # the segmenter is sure it's the person, but no single class reaches 1
    masks[4][hair] = .06
    return image, isnet, masks, cut


def _count_passes(monkeypatch, first, second):
    """rembg stub: `first` for the photo itself, `second` for the pass with a margin."""
    import rembg

    calls = []

    def remove(img, *a, **kw):
        calls.append(img.shape[:2])
        if img.shape[:2] == first.shape:
            return first
        pad = (img.shape[1] - first.shape[1]) // 2
        if isinstance(second, Exception):
            raise second
        return np.pad(second, ((0, 0), (pad, pad)))

    monkeypatch.setattr(rembg, "remove", remove)
    return calls


def test_hair_missed_on_a_patterned_wall_is_fully_opaque(patterned):
    image, _, _, cut = patterned
    r = cut()
    assert r.alpha[90:270, 236:304].min() >= 250
    assert np.abs(r.image[90:270, 236:304].astype(int) - image[90:270, 236:304]).max() <= 6


def test_no_see_through_seam_between_face_and_hair(patterned):
    _, _, _, cut = patterned
    assert cut().alpha[90:270, 214:236].min() >= 250


def test_headscarf_missed_on_a_patterned_wall_is_kept(patterned):
    _, _, masks, cut = patterned
    masks[5] = masks[1]
    masks[1] = 0
    assert cut().alpha[90:270, 214:304].min() >= 250


def test_wall_beside_the_hair_is_still_removed(patterned):
    _, _, _, cut = patterned
    r = cut()
    assert not r.alpha[310:390, 240:].any()
    assert (r.image[:50] == 244).all()


def test_second_look_adds_the_outer_hair(patterned, monkeypatch):
    image, isnet, masks, cut = patterned
    masks[1, 70:290, 224:316] = .85  # sure enough to miss it, not sure enough to restore it alone
    masks[4, 70:290, 224:316] = 0
    isnet[70:290, 224:316] = 40
    better = isnet.copy()
    better[70:290, 224:316] = 250
    calls = _count_passes(monkeypatch, isnet, better)
    r = cut()
    assert len(calls) == 2 and calls[1][1] > calls[0][1]
    assert r.alpha[90:270, 236:304].min() >= 240


def test_second_look_cannot_remove_or_bring_in_scenery(patterned, monkeypatch):
    _, isnet, masks, cut = patterned
    masks[1, 70:290, 224:316] = .85
    masks[4, 70:290, 224:316] = 0
    isnet[70:290, 224:316] = 40
    other = np.zeros_like(isnet)  # finds nothing of the person, but thinks the wall on the left is interesting
    other[:, :60] = 255
    _count_passes(monkeypatch, isnet, other)
    r = cut()
    assert r.alpha[70:290, 100:220].min() >= 250
    assert not r.alpha[:, :60].any()


def test_second_look_failure_keeps_the_first_result(patterned, monkeypatch):
    _, isnet, masks, cut = patterned
    masks[1, 70:290, 224:316] = .85
    masks[4, 70:290, 224:316] = 0
    isnet[70:290, 224:316] = 40
    calls = _count_passes(monkeypatch, isnet, RuntimeError("no memory"))
    r = cut()  # cut() asserts success
    assert len(calls) == 2
    assert r.alpha[70:290, 100:220].min() >= 250


@pytest.mark.parametrize("busy", [False, True])
def test_good_cutouts_need_no_second_look(scene, monkeypatch, busy):
    image, isnet, _, cut = scene
    if busy:
        wall = isnet == 0
        image[wall] = np.random.default_rng(5).integers(0, 256, image.shape).astype(np.uint8)[wall]
    calls = _count_passes(monkeypatch, isnet, isnet)
    cut()
    assert len(calls) == 1
