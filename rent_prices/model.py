"""XGBoost rent model with a price range and the effect of each feature."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .data import AMENITIES, FEATURES, distance_km, places

MODEL_FILE = Path(__file__).resolve().parents[1] / "models" / "rent_model.ubj"
INFO_FILE = MODEL_FILE.with_name("rent_model_info.json")

# The estimate must not fall when one of these values rises and everything else is the same.
RISING = {"square_feet", "bathrooms"}
PARAMS = dict(max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, min_child_weight=30, tree_method="hist", seed=42)
ROUNDS = 600
GROUPS = {
    **{name: "location" for name in ("latitude", "longitude", "northeast", "southeast")},
    **{name: "amenities" for name in AMENITIES}, "cats": "pets", "dogs": "pets",
}


@dataclass
class Estimate:
    rent: float
    low: float
    high: float
    average: float  # starting point of the effects
    effects: dict[str, float]  # 0.10 means 10% more


def features(homes: pd.DataFrame) -> pd.DataFrame:
    # Trees split north-south and east-west. The turned axes let them also follow diagonal borders.
    return homes[FEATURES].astype(float).assign(
        northeast=homes["latitude"] + homes["longitude"] / 1.3, southeast=homes["latitude"] - homes["longitude"] / 1.3
    )


class RentModel:
    def __init__(self, booster=None, limits=None):
        self.booster, self.limits = booster, limits

    @staticmethod
    def _train(homes: pd.DataFrame) -> xgb.Booster:
        table = features(homes)
        rules = tuple(int(name in RISING) for name in table)
        return xgb.train({**PARAMS, "monotone_constraints": rules}, xgb.DMatrix(table, label=np.log(homes["price"])), ROUNDS)

    def fit(self, homes: pd.DataFrame, coverage: float = 0.9) -> "RentModel":
        from sklearn.model_selection import GroupKFold  # only needed for training, not for the web app

        # The range comes from the errors at locations that the model did not see.
        self.cv_estimate = np.zeros(len(homes))
        for known, asked in GroupKFold(5, shuffle=True, random_state=42).split(homes, groups=places(homes)):
            self.cv_estimate[asked] = np.exp(self._train(homes.iloc[known]).predict(xgb.DMatrix(features(homes.iloc[asked]))))
        errors = np.log(homes["price"] / self.cv_estimate)
        tail = (1 - coverage) / 2
        self.limits = [float(np.quantile(errors, tail)), float(np.quantile(errors, 1 - tail))]
        self.booster = self._train(homes)
        return self

    def predict(self, homes: pd.DataFrame) -> pd.DataFrame:
        log_rent = self.booster.predict(xgb.DMatrix(features(homes))).astype(float)
        return pd.DataFrame({
            "rent": np.exp(log_rent), "low": np.exp(log_rent + self.limits[0]), "high": np.exp(log_rent + self.limits[1]),
        }, index=homes.index)

    def explain(self, home: dict) -> Estimate:
        """Estimate one rent. The effects multiply from the average rent to the estimate (TreeSHAP)."""
        frame = pd.DataFrame([home])
        table = features(frame)
        parts = self.booster.predict(xgb.DMatrix(table), pred_contribs=True)[0].astype(float)
        sums = {}
        for name, value in zip(table, parts):
            group = GROUPS.get(name, name)
            sums[group] = sums.get(group, 0.0) + value
        effects = {name: float(np.exp(value) - 1) for name, value in sums.items()}
        return Estimate(**self.predict(frame).iloc[0].to_dict(), average=float(np.exp(parts[-1])), effects=effects)

    def save(self) -> None:
        MODEL_FILE.parent.mkdir(exist_ok=True)
        self.booster.save_model(MODEL_FILE)
        INFO_FILE.write_text(json.dumps({"limits": self.limits}), encoding="utf-8")

    @classmethod
    def load(cls) -> "RentModel":
        return cls(xgb.Booster(model_file=MODEL_FILE), json.loads(INFO_FILE.read_text(encoding="utf-8"))["limits"])


def nearby_listings(listings: pd.DataFrame, home: dict, count: int = 5, radius_km: float = 25) -> pd.DataFrame:
    """The most similar listings around the home. The result can be empty."""
    distance = distance_km(home["latitude"], home["longitude"], listings["latitude"], listings["longitude"])
    near = listings.assign(distance_km=distance)[distance <= radius_km]
    difference = (
        (near["square_feet"] - home["square_feet"]).abs() / 200 + (near["bedrooms"] - home["bedrooms"]).abs()
        + (near["bathrooms"] - home["bathrooms"]).abs() + near["distance_km"] / 5
    )
    return near.loc[difference.nsmallest(count).index]


def city_table(listings: pd.DataFrame, fewest: int = 30) -> pd.DataFrame:
    """Middle point, number of listings and usual rent of each city with enough listings."""
    table = listings.groupby(["city", "state"]).agg(
        latitude=("latitude", "median"), longitude=("longitude", "median"), listings=("price", "size"), usual_rent=("price", "median")
    )
    return table[table["listings"] >= fewest].reset_index()
