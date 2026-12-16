from math import asin, cos, radians, sin, sqrt

METRO_CENTERS: dict[str, tuple[float, float]] = {
    "philadelphia": (39.9526, -75.1652),
    "tampa": (27.9506, -82.4572),
    "new_orleans": (29.9511, -90.0715),
    "nashville": (36.1627, -86.7816),
    "saint_louis": (38.6270, -90.1994),
    "indianapolis": (39.7684, -86.1581),
    "tucson": (32.2226, -110.9747),
    "reno": (39.5296, -119.8138),
    "edmonton": (53.5461, -113.4938),
    "santa_barbara": (34.4208, -119.6982),
    "boise": (43.6150, -116.2023),
}
MAX_METRO_KM = 150.0


def assign_metro(lat: float, lon: float) -> str | None:
    def distance(center: tuple[float, float]) -> float:
        center_lat, center_lon = center
        haversine = (
            sin(radians(center_lat - lat) / 2) ** 2
            + cos(radians(lat)) * cos(radians(center_lat)) * sin(radians(center_lon - lon) / 2) ** 2
        )
        return 6371.0 * 2 * asin(sqrt(min(1.0, max(0.0, haversine))))

    nearest = min(METRO_CENTERS, key=lambda metro: distance(METRO_CENTERS[metro]))
    return nearest if distance(METRO_CENTERS[nearest]) <= MAX_METRO_KM else None
