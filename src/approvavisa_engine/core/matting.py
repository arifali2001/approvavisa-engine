"""Combine portrait classes with fine detail from ISNet and, on plain walls, the photo."""
from __future__ import annotations

import cv2
import numpy as np


def _grow(mask, radius):
    size = 2 * radius + 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)


def _smooth(value, lo, hi):
    t = np.clip((value - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def portrait_prior(masks):
    """Select the connected portrait with the most central face evidence.

    A detached hand, a phone, and even another person's clothes can be salient.
    Only let the selected portrait lend ISNet support. A small margin keeps wisps
    just beyond the low-resolution segmenter's boundary.
    """
    background, hair, skin, face, clothes, other = masks
    person = 1 - background
    h, w = person.shape
    radius = max(1, round(min(h, w) * .008))
    count, labels = cv2.connectedComponents((person > .4).astype(np.uint8))
    if count > 2:
        x = np.linspace(-1, 1, w, dtype=np.float32)
        weight = (face + .02 * person) * (1 - .85 * x**2)
        scores = np.bincount(labels.ravel(), weight.ravel(), minlength=count)
        selected = labels == (1 + scores[1:].argmax())
        support = _grow(selected, 4 * radius) & ((labels == 0) | selected)
    else:
        support = person > 0
    # Bare skin at the sides of the head is often a raised arm. Keep the neck
    # and shoulders, but don't rescue unrelated skin beside the face.
    ys, xs = np.nonzero((face > .65) & support)
    if len(xs) > 20:
        margin = max(2 * radius, int(.22 * (xs.max() - xs.min())))
        side = (np.arange(w) < xs.min() - margin) | (np.arange(w) > xs.max() + margin)
        support &= ~((skin > .6) & side & (np.arange(h)[:, None] < ys.max()))
    person = person * support
    # Clothes lost at a frame edge need a stronger prior than hair. Only
    # rescue hair/headwear interiors so a blurry class boundary stays soft.
    apparel = np.clip((clothes - .48) / .37, 0, 1)
    detail = np.maximum.reduce((face, hair, skin, other))
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
    interior = cv2.erode(detail, kernel)
    rescue = np.maximum(apparel, np.clip((interior - .72) / .25, 0, 1))
    # A single class rarely tops .92, which left hair ISNet had missed ~80 % opaque, and eroding
    # class by class cut a see-through seam between hair (or a headscarf) and the face. Away from
    # the outline all classes together decide, and those pixels are fully opaque.
    whole = cv2.erode(person, kernel)
    rescue = np.maximum(rescue, np.clip((whole - .8) / .15, 0, 1))
    return person, rescue * support, clothes * support


def combine(isnet, person, rescue):
    """Keep the model's soft transition, suppress scenery and restore confident omissions."""
    size = isnet.shape[::-1]
    gate = cv2.resize(np.clip((person - .25) * 2, 0, 1), size)
    alpha = cv2.min(isnet, (gate * 255).astype(np.uint8))
    # A frame filled entirely by the subject provides no reliable boundary
    # for a rescue. Retain fractional opacity from the matting model there.
    if person.min() < .9:
        alpha = cv2.max(alpha, cv2.resize((rescue * 255).astype(np.uint8), size))
    return alpha


def see_through(person, alpha):
    """Share of the portrait (0..1) the person model is sure of but the matte leaves mostly transparent."""
    small = cv2.resize(alpha, person.shape[::-1], interpolation=cv2.INTER_AREA)
    return float(((person > .8) & (small < 130)).sum() / max(1, int((person > .5).sum())))


def _fill(image, samples, radius):
    """Normalized convolution. Only sampled colours contribute, even right at an edge.

    Two box passes approximate a Gaussian with constant work per pixel. Expand the
    neighbourhood only where the previous scale didn't have enough samples.
    """
    weights = samples.astype(np.float32)
    data = np.dstack((image * weights[:, :, None], weights))
    result = np.empty_like(image)
    missing = np.ones(samples.shape, bool)
    while radius <= max(image.shape[:2]):
        size = (2 * radius + 1,) * 2
        blurred = cv2.blur(cv2.blur(data, size), size)
        use = missing & (blurred[:, :, 3] > .02)
        result[use] = blurred[use, :3] / blurred[use, 3:4]
        missing[use] = False
        if not missing.any():
            break
        radius *= 2
    if missing.any():
        result[missing] = image[samples].mean(axis=0)
    return result


def _project(image, fg, wall):
    """Solve I = a F + (1 - a) B along the local colour line."""
    delta = fg - wall
    contrast = np.einsum("...i,...i->...", delta, delta)
    projection = np.einsum("...i,...i->...", image - wall, delta)
    return np.clip(projection / np.maximum(contrast, 400), 0, 1), contrast


def wall_matte(image, isnet, prior, model, target):
    """Return a composite and matte, or None when there isn't a predictable wall.

    Estimate colour fields on a bounded grid. Solve only the uncertain pixels at
    camera resolution, so full-frame retries don't need a stack of float RGB frames.
    """
    person, _, clothes = prior
    h, w = person.shape
    size = (w, h)
    photo = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    salient = cv2.resize(isnet, size, interpolation=cv2.INTER_AREA)
    r = max(1, round(min(h, w) * .007))
    # Even bare walls can have ~.084 summed person probability (five small
    # class scores). A threshold below that would leave no wall to sample.
    possible = (person > .14) | ((salient > 20) & _grow(person > .15, 4 * r))
    sure_wall = ~_grow(possible | (salient > 20), r)
    if sure_wall.mean() < .085:
        return None
    # The residual over a broad neighbourhood rejects furniture and texture
    # without penalizing a smooth lighting gradient across a wall.
    kernel = (8 * r + 1,) * 2
    weight = sure_wall.astype(np.float32)
    local = cv2.blur(photo * weight[:, :, None], kernel)
    local /= np.maximum(cv2.blur(weight, kernel), .001)[:, :, None]
    residual = cv2.absdiff(photo, local)[sure_wall]
    if residual.mean() > 4 or (residual.max(axis=1) > 15).mean() > .05:
        return None
    # Highly saturated walls can have the same hue as ears and skin. Their
    # reflected colour also breaks the assumption of a clean foreground.
    wall_colour = np.mean(photo[sure_wall], axis=0)
    if np.ptp(wall_colour) > 105:
        return None
    core = ~_grow((salient < 240) | (person < .5), r)
    core |= ~_grow(clothes < .8, 2 * r)
    if core.mean() < .025:
        return None

    # Both networks can miss a dark ponytail beside the neck. Do not sample
    # it as wall. Require a dark interior connected to the portrait to avoid
    # promoting a separate object or a soft shadow.
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    dark = gray < min(75, wall_colour.mean() - 100)
    # ISNet may keep the ponytail while the person model rejects it. In
    # that case it lies in the unknown band rather than the sure wall.
    missed = ~_grow(~(dark & (person < .2)), r)
    if missed.any():
        _, labels = cv2.connectedComponents((dark | _grow(core, 2 * r)).astype(np.uint8))
        attached = dark & np.isin(labels, np.unique(labels[core]))
        attached &= _grow(person > .5, 12 * r)
        possible |= attached
        sure_wall &= ~_grow(attached, r)
        if sure_wall.mean() < .085:
            return None
        core |= ~_grow(~attached, 1)

    fg = _fill(photo, core, r)
    wall = _fill(photo, sure_wall, r)
    first, contrast = _project(photo, fg, wall)
    # Include shaded wall close to hair on the second pass. Do not learn a
    # pale shirt as wall just because it projects to nearly zero.
    gaps = (first < .07) & (contrast > 1600) & ~core & (person < .9)
    wall = _fill(photo, sure_wall | ~_grow(~gaps, 1), max(1, r // 2))

    full = isnet.shape[::-1]
    band = _grow(possible, 2 * r) & ~core
    # A soft cast shadow may project onto dark hair colour. Fine hair has
    # local structure even when the class confidence is low at the tips.
    texture = cv2.absdiff(gray, cv2.blur(gray, (5, 5)))
    alpha = cv2.resize(core.astype(np.uint8) * 255, full, interpolation=cv2.INTER_NEAREST)
    output = np.full_like(image, target)
    cv2.copyTo(image, alpha, output)
    yy, xx = np.nonzero(cv2.resize(band.astype(np.uint8), full, interpolation=cv2.INTER_NEAREST))
    # Resample colour fields only at band coordinates. OpenCV remap requires
    # both output dimensions to fit a signed short.
    for start in range(0, len(yy), 30000):
        y, x = yy[start:start + 30000], xx[start:start + 30000]
        u = ((x.astype(np.float32) + .5) * w / full[0] - .5)[:, None]
        v = ((y.astype(np.float32) + .5) * h / full[1] - .5)[:, None]

        def sample(field):
            return cv2.remap(field, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]

        source = image[y, x].astype(np.float32)
        bg = sample(wall)
        foreground = sample(fg)
        a, distance = _project(source, foreground, bg)
        a *= _smooth(a, .065, .17)
        # Little colour separation or an implausible colour line (e.g. the
        # edge of a white collar beside a dark jacket) favours the models.
        confidence = _smooth(distance, 400, 3600)
        error = np.abs(source - bg - a[:, None] * (foreground - bg)).max(axis=1)
        confidence *= 1 - _smooth(error, 22, 55)
        learned = model[y, x] / np.float32(255)
        a = learned + confidence * (a - learned)
        # Reject darker wall patches unsupported by either person evidence
        # or a convincing dark strand. Preserve high-contrast fine detail.
        p = sample(person)
        unsupported = (p < .15) & (isnet[y, x] < 130) & (a < .55)
        a[unsupported & (sample(texture) < 4)] = 0
        a[a < .01] = 0
        alpha[y, x] = np.rint(a * 255).astype(np.uint8)
        # At low confidence use the model composite. Else subtract the
        # estimated old backdrop contribution without dimming the hair twice.
        old = source + confidence[:, None] * (bg - source)
        colour = source + (1 - a[:, None]) * (target - old)
        colour[a == 0] = target
        output[y, x] = np.clip(np.rint(colour), 0, 255).astype(np.uint8)
    return output, alpha
