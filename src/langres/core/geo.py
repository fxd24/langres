"""Distance between coordinates: one pure function that needs only numpy."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["EARTH_RADIUS_METRES", "haversine_metres"]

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
