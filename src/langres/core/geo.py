"""Distance between coordinates, for arrays (numpy) and for one pair (``math``)."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["EARTH_RADIUS_METRES", "haversine_metres", "point_distance_metres"]

#: Mean radius of the Earth (IUGG), which is what haversine's sphere assumes.
EARTH_RADIUS_METRES = 6_371_008.8


def haversine_metres(
    latitude_a: ArrayLike, longitude_a: ArrayLike, latitude_b: ArrayLike, longitude_b: ArrayLike
) -> NDArray[np.float64]:
    """Great-circle distance in metres between coordinates in decimal degrees.

    Inputs are numbers or arrays that broadcast together, so one call can score many
    pairs. The Earth is treated as a sphere, which is off by at most about 0.5%.

    Args:
        latitude_a: Latitude of the first point. ``None`` or NaN means unknown.
        longitude_a: Longitude of the first point.
        latitude_b: Latitude of the second point.
        longitude_b: Longitude of the second point.

    Returns:
        The distances, NaN where any coordinate is unknown. Numbers give a
        zero-dimensional array, which ``float()`` accepts.

    Raises:
        ValueError: If a latitude is outside [-90, 90] or a longitude is outside
            [-180, 180]. Swapped arguments are often caught this way.
    """
    lat_a, lon_a, lat_b, lon_b = (
        np.asarray(value, dtype=np.float64)
        for value in (latitude_a, longitude_a, latitude_b, longitude_b)
    )
    for name, limit, values in (
        ("latitude", 90, (lat_a, lat_b)),
        ("longitude", 180, (lon_a, lon_b)),
    ):
        if any(np.any(np.abs(value) > limit) for value in values):
            raise ValueError(f"{name} must be between -{limit} and {limit} degrees")
    lat_a, lon_a, lat_b, lon_b = map(np.radians, (lat_a, lon_a, lat_b, lon_b))
    half_chord = (
        np.sin((lat_b - lat_a) / 2) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin((lon_b - lon_a) / 2) ** 2
    )
    # Rounding can push opposite points a hair above 1, where arcsin is undefined.
    metres = 2 * EARTH_RADIUS_METRES * np.arcsin(np.sqrt(np.minimum(half_chord, 1.0)))
    return np.asarray(metres, dtype=np.float64)


def point_distance_metres(
    latitude_a: float, longitude_a: float, latitude_b: float, longitude_b: float
) -> float:
    """:func:`haversine_metres` for one pair of known points, about 20 times faster.

    numpy is slow on single numbers, and a comparator calls this once per pair.

    Raises:
        ValueError: If a latitude is outside [-90, 90] or a longitude is outside
            [-180, 180]. NaN is outside too.
    """
    for name, limit, first, second in (
        ("latitude", 90, latitude_a, latitude_b),
        ("longitude", 180, longitude_a, longitude_b),
    ):
        if not (abs(first) <= limit and abs(second) <= limit):
            raise ValueError(f"{name} must be between -{limit} and {limit} degrees")
    lat_a, lat_b = math.radians(latitude_a), math.radians(latitude_b)
    delta = math.radians(longitude_b) - math.radians(longitude_a)
    half_chord = (
        math.sin((lat_b - lat_a) / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta / 2) ** 2
    )
    return 2 * EARTH_RADIUS_METRES * math.asin(math.sqrt(min(half_chord, 1.0)))
