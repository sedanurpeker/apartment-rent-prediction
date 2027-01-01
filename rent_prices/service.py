"""Answers for the web app as plain dictionaries."""

from functools import cache

from .data import LOCATION, distance_km, load_listings
from .model import RentModel, city_table, nearby_listings

FARTHEST_KM = 75


class NoListingsNearby(Exception):
    """The point is too far from every listing, for example in the sea or in another country."""


@cache
def load():
    """Read the model and the listings once and keep them in memory."""
    listings = load_listings()
    return RentModel.load(), listings, city_table(listings)


def compare_cities(home: dict) -> list[dict]:
    """Estimated rent of the same home in every city with enough listings. These are the points of the map."""
    model, _, cities = load()
    homes = cities[LOCATION].assign(**home)
    rents = model.predict(homes)["rent"].round().astype(int)
    return cities.assign(rent=rents).to_dict("records")


def estimate(home: dict, latitude: float, longitude: float) -> dict:
    """Rent, range, effects and similar listings for one home at one point."""
    model, listings, _ = load()
    if distance_km(latitude, longitude, listings["latitude"], listings["longitude"]).min() > FARTHEST_KM:
        raise NoListingsNearby

    home = {**home, "latitude": latitude, "longitude": longitude}
    result = model.explain(home)
    similar = nearby_listings(listings, home)
    columns = ["price", "square_feet", "bedrooms", "bathrooms", "city", "state", "latitude", "longitude", "distance_km"]
    effects = sorted(result.effects.items(), key=lambda item: -abs(item[1]))
    return {
        "rent": round(result.rent), "low": round(result.low), "high": round(result.high), "average_rent": round(result.average),
        "effects": [{"name": name, "percent": round(100 * value, 1)} for name, value in effects],
        "similar_listings": similar[columns].round({"distance_km": 1}).to_dict("records"),
    }
