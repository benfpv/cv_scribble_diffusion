"""Tests for the shapes and icons that the window is drawn with."""

import numpy as np
import pytest

from cv_scribble_diffusion.ui import icons
from cv_scribble_diffusion.ui.shapes import (
    box,
    box_edge,
    colour_wheel,
    disc,
    paint,
    paint_centred,
    ring,
    soft_box,
)

WHITE = (255, 255, 255)


def test_paint_covers_what_the_mask_covers():
    image = np.full((4, 6, 3), 100, dtype=np.uint8)
    paint(image, np.array([[255, 128, 0]], dtype=np.uint8), 1, 2, (0, 100, 200))
    assert tuple(image[2, 1]) == (0, 100, 200)
    assert np.allclose(image[2, 2].astype(int), (50, 100, 150), atol=1)
    image[2, 1:3] = 100
    assert np.all(image == 100)


def test_paint_lets_shine_through_what_was_there():
    image = np.full((1, 1, 3), 100, dtype=np.uint8)
    paint(image, np.full((1, 1), 255, dtype=np.uint8), 0, 0, (200, 200, 200), strength=0.25)
    assert np.allclose(image, 125, atol=1)
    before = image.copy()
    paint(image, np.full((1, 1), 255, dtype=np.uint8), 0, 0, WHITE, strength=0.0)
    assert np.array_equal(image, before)


@pytest.mark.parametrize("x, y", [(-3, 2), (17, 2), (5, -4), (5, 13), (-50, 0), (50, 50)])
def test_paint_is_cut_off_at_the_edge(x, y):
    """Also when it takes its colours from a picture."""
    mask, colours = disc(4.0), np.random.default_rng(0).integers(0, 255, (9, 9, 3), np.uint8)
    whole = np.zeros((116, 120, 3), dtype=np.uint8)
    paint(whole, mask, 50 + x, 50 + y, colours)
    image = np.zeros((16, 20, 3), dtype=np.uint8)
    paint(image, mask, x, y, colours)
    assert np.array_equal(image, whole[50:66, 50:70])


@pytest.mark.parametrize("radius", [0.8, 1.0, 5.3, 12.0])
def test_round_shapes_have_their_size_and_their_middle(radius):
    for mask, reach in ((disc(radius), radius), (ring(radius, 1.5), radius + 0.75)):
        assert mask.shape[0] == mask.shape[1] and mask.shape[0] % 2 == 1
        assert np.array_equal(mask, mask[::-1]) and np.array_equal(mask, mask[:, ::-1])
        covered = np.flatnonzero(mask[mask.shape[0] // 2])
        assert abs(covered[-1] - covered[0] + 1 - 2 * reach) <= 2
    middle = disc(radius).shape[0] // 2
    assert disc(radius)[middle, middle] == 255
    assert radius < 2 or ring(radius, 1.5)[ring(radius, 1.5).shape[0] // 2].min() == 0
    assert abs(disc(radius).sum() / 255 - np.pi * radius ** 2) < 0.12 * np.pi * radius ** 2 + 0.6


def test_centred_shape_has_its_middle_there():
    image = np.zeros((41, 41, 3), dtype=np.uint8)
    paint_centred(image, disc(6.0), 20, 18, WHITE)
    ys, xs = np.nonzero(image[:, :, 0])
    assert (xs.min() + xs.max()) / 2 == 20 and (ys.min() + ys.max()) / 2 == 18


@pytest.mark.parametrize("size, radius", [((40, 20), 6), ((40, 20), 10), ((41, 21), 99),
                                          ((1, 1), 0), ((30, 2), 0), ((9, 9), 4.5)])
def test_box_is_filled_except_for_its_corners(size, radius):
    width, height = size
    mask = box(width, height, radius)
    assert mask.shape == (height, width)
    assert np.all(mask[height // 2, 1:-1] == 255) and np.all(mask[1:-1, width // 2] == 255)
    assert (mask[0, 0] == 255) == (radius == 0)


def test_edge_of_a_box_is_empty_inside():
    mask = box_edge(60, 30, 15, 2)
    assert np.all(mask[:2, 30] == 255) and np.all(mask[-2:, 30] == 255)
    assert np.all(mask[15, :2] > 200) and not mask[4:-4, 16:-16].any()


def test_soft_box_fades_out():
    mask = soft_box(40, 4, 3.0)
    assert mask.shape == (4 + 18, 40 + 18)
    column = mask[:, 29].astype(int)
    assert column.argmax() in (10, 11) and np.all(np.diff(column[:11]) >= 0)
    assert column[0] <= 2


def test_colour_wheel_has_every_colour_around_white():
    wheel, mask = colour_wheel(10.0), disc(10.0)
    assert wheel.shape[:2] == mask.shape
    assert wheel[10, 10].min() > 230
    rim = np.array([wheel[round(10 + 8 * np.sin(a)), round(10 + 8 * np.cos(a))]
                    for a in np.linspace(0, 6.2, 24)], dtype=int)
    for channel in range(3):
        others = np.delete(rim, channel, axis=1).max(axis=1)
        assert (rim[:, channel] >= others).any() and (rim[:, channel] < others - 60).any()


@pytest.mark.parametrize("size", [9.5, 19.0, 38.0])
@pytest.mark.parametrize("name", sorted(icons._ICONS))
def test_icon_is_not_cut_off(name, size):
    mask = icons.icon(name, size, size / 13)
    assert mask.shape[0] == mask.shape[1] >= size
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    assert mask.max() > 150 and edge.max() <= mask.max() // 2
