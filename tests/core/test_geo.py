"""Tests for the distance between coordinates."""

import math

import numpy as np
import pytest

from langres.core.geo import EARTH_RADIUS_METRES, haversine_metres, point_distance_metres


def test_one_degree_of_latitude_and_of_longitude_at_sixty_degrees() -> None:
    degree = math.radians(1) * EARTH_RADIUS_METRES
    assert float(haversine_metres(0, 0, 1, 0)) == pytest.approx(degree)
    # At 60 degrees north a degree of longitude is half as long.
    assert float(haversine_metres(60, 0, 60, 1)) == pytest.approx(degree / 2, rel=1e-4)


def test_paris_to_london_matches_the_known_distance() -> None:
    assert float(haversine_metres(48.8566, 2.3522, 51.5074, -0.1278)) == pytest.approx(
        343_560, rel=1e-3
    )


def test_same_point_opposite_points_and_the_date_line() -> None:
    assert float(haversine_metres(12.5, 99.1, 12.5, 99.1)) == 0
    half_way_round = math.pi * EARTH_RADIUS_METRES
    assert float(haversine_metres(37.3, 10.7, -37.3, -169.3)) == pytest.approx(half_way_round)
    across = float(haversine_metres(0, 179.999, 0, -179.999))
    assert across == pytest.approx(float(haversine_metres(0, 0, 0, 0.002)), rel=1e-6)


def test_arrays_broadcast_and_unknown_coordinates_give_nan() -> None:
    metres = haversine_metres([1.0, None, 3.0], [1.0, 2.0, float("nan")], 1.0, 1.0)
    assert metres.shape == (3,)
    assert metres[0] == 0
    assert np.isnan(metres[1:]).all()


@pytest.mark.parametrize("point", [(91, 0), (-90.1, 0)])
def test_latitude_out_of_range_is_an_error(point: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="latitude must be between -90 and 90"):
        haversine_metres(0, 0, *point)


def test_longitude_out_of_range_is_an_error() -> None:
    with pytest.raises(ValueError, match="longitude must be between -180 and 180"):
        haversine_metres([0, 0], [0, 181], 0, 0)


def test_one_pair_gives_the_same_distance_as_arrays() -> None:
    rng = np.random.default_rng(0)
    corners = [(lat, lon) for lat in (-90, -45.5, 0, 90) for lon in (-180, -0.001, 0, 77, 180)]
    points = [*corners, *zip(rng.uniform(-90, 90, 30), rng.uniform(-180, 180, 30), strict=True)]
    points += [(lat + 1e-6, lon) for lat, lon in points[-10:]]
    for a in points:
        for b in points:
            expected = float(haversine_metres(*a, *b))
            # Opposite points are the ill-conditioned case: there a rounding error in
            # the last digit is worth about 0.2 m.
            near_opposite = expected > 0.999 * math.pi * EARTH_RADIUS_METRES
            tolerance = {"abs": 0.5} if near_opposite else {"rel": 1e-9, "abs": 0.0}
            assert point_distance_metres(*a, *b) == pytest.approx(expected, **tolerance)


@pytest.mark.parametrize(
    ("point", "message"),
    [((91, 0), "latitude"), ((0, -181), "longitude"), ((math.nan, 0), "latitude")],
)
def test_one_pair_rejects_impossible_coordinates(point: tuple[float, float], message: str) -> None:
    for a, b in ((point, (0, 0)), ((0, 0), point)):
        with pytest.raises(ValueError, match=message):
            point_distance_metres(*a, *b)
