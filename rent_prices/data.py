"""Clean the rental listings and prepare the model features."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LISTINGS_FILE = ROOT / "data" / "listings.csv.gz"

# Column names of the model and the names of the amenities in the original data.
AMENITIES = {
    "parking": "Parking", "pool": "Pool", "gym": "Gym", "patio": "Patio/Deck", "washer_dryer": "Washer Dryer",
    "storage": "Storage", "clubhouse": "Clubhouse", "dishwasher": "Dishwasher", "air_conditioning": "AC",
    "refrigerator": "Refrigerator", "fireplace": "Fireplace", "cable_tv": "Cable or Satellite",
    "playground": "Playground", "internet": "Internet Access", "wood_floors": "Wood Floors", "gated": "Gated",
    "tennis": "Tennis", "elevator": "Elevator", "hot_tub": "Hot Tub", "view": "View", "doorman": "Doorman",
}
HOME = ["square_feet", "bedrooms", "bathrooms"]
LOCATION = ["latitude", "longitude"]
YES_NO = ["cats", "dogs", *AMENITIES]
FEATURES = HOME + LOCATION + YES_NO


def clean(raw: pd.DataFrame, report=lambda text: None) -> pd.DataFrame:
    """Keep monthly apartment rents with a real location, once each."""
    def keep(rows: pd.Series, reason: str) -> None:
        nonlocal raw
        report(f"{(~rows).sum():>6,} removed: {reason}")
        raw = raw[rows]

    report(f"{len(raw):>6,} listings")
    keep((raw["category"] == "housing/rent/apartment") & (raw["price_type"] == "Monthly"), "not a monthly apartment rent")
    keep(raw[["price", "latitude", "longitude", "cityname", "state", "bedrooms"]].notna().all(axis=1), "price, location or bedrooms missing")
    keep(~raw["state"].isin(["AK", "HI"]), "Alaska and Hawaii (too few listings)")
    raw = raw.sort_values("time")
    same_home = ["latitude", "longitude", "price", "square_feet", "bedrooms", "bathrooms"]
    keep(~raw.duplicated(same_home, keep="last"), "repeated listings")
    per_foot = raw["price"] / raw["square_feet"]
    keep(raw["price"].between(300, 10_000) & raw["square_feet"].between(150, 6_000) & per_foot.between(0.25, 15), "impossible or extreme values")
    report(f"{len(raw):>6,} listings left")

    table = raw[["price", "square_feet"]].astype(int)
    table["bedrooms"] = raw["bedrooms"].astype(int)
    table["bathrooms"] = raw["bathrooms"].fillna(1)
    table[["city", "state"]] = raw[["cityname", "state"]]
    table[LOCATION] = raw[LOCATION].round(4)
    table["month"] = pd.to_datetime(raw["time"], unit="s").dt.strftime("%Y-%m")
    pets = raw["pets_allowed"].fillna("").str.split(",")
    table["cats"], table["dogs"] = (pets.map(lambda values: int(name in values)) for name in ("Cats", "Dogs"))
    amenities = raw["amenities"].fillna("").str.split(",").map(set)
    for column, name in AMENITIES.items():
        table[column] = amenities.map(lambda values: int(name in values))
    return table.reset_index(drop=True)


def load_listings() -> pd.DataFrame:
    return pd.read_csv(LISTINGS_FILE)


def places(listings: pd.DataFrame) -> pd.Series:
    """One number for each location. Many listings are flats in the same building or area."""
    return listings.groupby(LOCATION).ngroup()


def distance_km(latitude, longitude, latitudes, longitudes) -> np.ndarray:
    a, b, c, d = (np.radians(np.asarray(value, dtype=float)) for value in (latitude, longitude, latitudes, longitudes))
    part = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(part))
