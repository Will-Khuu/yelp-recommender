import pytest

from recsys.data.metros import METRO_CENTERS, assign_metro


@pytest.mark.parametrize("metro,center", METRO_CENTERS.items())
def test_centers(metro, center):
    assert assign_metro(*center) == metro


def test_between_centers():
    first = METRO_CENTERS["indianapolis"]
    second = METRO_CENTERS["saint_louis"]
    point = tuple(a + 0.1 * (b - a) for a, b in zip(first, second, strict=True))
    assert assign_metro(*point) == "indianapolis"


def test_far_away():
    assert assign_metro(0, 0) is None
