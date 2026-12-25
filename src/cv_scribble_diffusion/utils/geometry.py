"""Pure geometry helpers shared across UI and generation layers."""

from typing import Tuple

Region = Tuple[int, int, int, int]  # x1, y1, x2, y2; the last two are outside


def contains(region: Region, x: int, y: int) -> bool:
    """Whether a point is inside *region*."""
    x1, y1, x2, y2 = region
    return x1 <= x < x2 and y1 <= y < y2


def overlap(one: Region, other: Region) -> bool:
    """Whether two regions have a point in common."""
    return (one[0] < other[2] and other[0] < one[2]
            and one[1] < other[3] and other[1] < one[3])


def scale_region(region: Region, from_size: Tuple[int, int], to_size: Tuple[int, int]) -> Region:
    """Map *region* of a picture to the same part of the picture in another size."""
    x1, y1, x2, y2 = region
    (from_width, from_height), (to_width, to_height) = from_size, to_size
    return (x1 * to_width // from_width, y1 * to_height // from_height,
            x2 * to_width // from_width, y2 * to_height // from_height)
