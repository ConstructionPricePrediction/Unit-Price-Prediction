from __future__ import annotations

from math import asin, cos, radians, sin, sqrt


LOCATION_REFERENCE_POINTS: dict[str, dict[str, tuple[float, float]]] = {
    "TX": {
        "Abilene": (32.4487, -99.7331),
        "Amarillo": (35.2220, -101.8313),
        "Atlanta": (33.1137, -94.1644),
        "Austin": (30.2672, -97.7431),
        "Beaumont": (30.0802, -94.1266),
        "Brownwood": (31.7093, -98.9912),
        "Bryan": (30.6744, -96.3700),
        "Childress": (34.4265, -100.2040),
        "Corpus Christi": (27.8006, -97.3964),
        "Dallas": (32.7767, -96.7970),
        "El Paso": (31.7619, -106.4850),
        "Fort Worth": (32.7555, -97.3308),
        "Houston": (29.7604, -95.3698),
        "Laredo": (27.5036, -99.5076),
        "Lubbock": (33.5779, -101.8552),
        "Lufkin": (31.3382, -94.7291),
        "Odessa": (31.8457, -102.3676),
        "Paris": (33.6609, -95.5555),
        "Pharr": (26.1948, -98.1836),
        "San Angelo": (31.4638, -100.4370),
        "San Antonio": (29.4241, -98.4936),
        "Tyler": (32.3513, -95.3011),
        "Waco": (31.5493, -97.1467),
        "Wichita Falls": (33.9137, -98.4934),
        "Yoakum": (29.2877, -97.1519),
    },
    "MN": {
        "1": (46.7867, -92.1005),
        "2": (47.4736, -94.8803),
        "3": (46.3433, -94.2867),
        "4": (46.8172, -95.8453),
        "6": (44.0121, -92.4802),
        "7": (44.1636, -93.9994),
        "8": (45.1224, -95.0433),
        "M": (45.0061, -93.1566),
    },
    "OR": {
        "1": (45.5152, -122.6784),
        "2": (44.9429, -123.0351),
        "3": (43.2165, -123.3417),
        "4": (44.0582, -121.3153),
        "5": (45.3246, -118.0877),
    },
    "WA": {
        "Eastern": (47.6588, -117.4260),
        "Marine": (47.6062, -122.3321),
        "North Central": (47.4235, -120.3103),
        "Northwest": (47.7557, -122.3415),
        "Olympia SVC Center": (47.0379, -122.9007),
        "Olympic": (47.0379, -122.9007),
        "South Central": (46.6021, -120.5059),
        "Southwest": (45.6280, -122.6739),
    },
}


def _haversine_miles(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1 = map(radians, a)
    lat2, lon2 = map(radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    hav = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * 3958.8 * asin(sqrt(hav))


def nearby_locations(state: str, location: str, limit: int = 6) -> list[str]:
    points = LOCATION_REFERENCE_POINTS.get(state, {})
    canonical = next(
        (
            name
            for name in points
            if name.casefold() == str(location).strip().casefold()
        ),
        None,
    )
    if canonical is None:
        return []
    origin = points[canonical]
    ranked = sorted(
        (
            (_haversine_miles(origin, point), name)
            for name, point in points.items()
            if name != canonical
        ),
        key=lambda pair: (pair[0], pair[1]),
    )
    return [name for _, name in ranked[:limit]]
