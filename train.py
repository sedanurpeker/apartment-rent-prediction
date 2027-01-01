"""Compare the models at new locations, train the rent model and save the results."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rent_prices.data import ROOT, load_listings, places
from rent_prices.model import RentModel, features

SEED = 42


def errors(rent, estimate) -> dict:
    share = np.abs(estimate / rent - 1)
    return {"mape": 100 * np.mean(share), "median_error": 100 * np.median(share), "mae": np.mean(np.abs(estimate - rent))}


def usual_rent(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """No machine learning: the median rent for the same city and bedrooms, or of the state if the city is new."""
    city, state = ["city", "state", "bedrooms"], ["state", "bedrooms"]
    by_city = test.merge(train.groupby(city)["price"].median().rename("usual").reset_index(), on=city, how="left")["usual"]
    by_state = test.merge(train.groupby(state)["price"].median().rename("usual").reset_index(), on=state, how="left")["usual"]
    return by_city.fillna(by_state).fillna(train["price"].median()).to_numpy()


def ridge_table(homes: pd.DataFrame, states: list[str]) -> pd.DataFrame:
    table = homes.drop(columns=["price", "city", "state", "month", "latitude", "longitude"]).assign(square_feet=np.log(homes["square_feet"]))
    return pd.concat([table, pd.DataFrame({f"state={name}": homes["state"] == name for name in states})], axis=1).astype(float)


def main() -> None:
    listings = load_listings()
    location = places(listings)
    city = listings.groupby(["city", "state"]).ngroup()
    train_index, test_index = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(listings, groups=location))
    train, test = listings.iloc[train_index], listings.iloc[test_index]
    print(f"{len(train):,} listings for training, {len(test):,} at {location.iloc[test_index].nunique():,} new locations for the test")

    estimates = {"Usual rent of the city": usual_rent(train, test)}
    states = sorted(train["state"].unique())
    ridge = make_pipeline(StandardScaler(), Ridge(10)).fit(ridge_table(train, states), np.log(train["price"]))
    estimates["Ridge regression"] = np.exp(ridge.predict(ridge_table(test, states)))
    forest = RandomForestRegressor(200, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=SEED)
    estimates["Random Forest"] = np.exp(forest.fit(features(train), np.log(train["price"])).predict(features(test)))
    model = RentModel().fit(train)
    answer = model.predict(test)
    estimates["XGBoost"] = answer["rent"].to_numpy()

    results = pd.DataFrame([{"model": name, **errors(test["price"].to_numpy(), estimate)} for name, estimate in estimates.items()])
    print(results.round(1).to_string(index=False))
    print(f"Cross-validation MAPE: {errors(train['price'].to_numpy(), model.cv_estimate)['mape']:.1f}%")
    inside = test["price"].between(answer["low"], answer["high"]).mean()
    print(f"Test homes inside the 90% range: {inside:.1%}")

    # The same model with other test methods. A random split puts flats of one building in both parts.
    methods = [{"test": "New location", "mape": results.iloc[-1]["mape"]}]
    for name, split in (
        ("Random listings", ShuffleSplit(1, test_size=0.2, random_state=SEED).split(listings)),
        ("New city", GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(listings, groups=city)),
    ):
        known, asked = next(split)
        predicted = np.exp(RentModel._train(listings.iloc[known]).predict(xgb.DMatrix(features(listings.iloc[asked]))))
        methods.append({"test": name, "mape": errors(listings["price"].iloc[asked].to_numpy(), predicted)["mape"]})
    methods = pd.DataFrame(methods).sort_values("mape")
    print(methods.round(1).to_string(index=False))

    (ROOT / "models").mkdir(exist_ok=True)
    results.to_csv(ROOT / "models" / "results.csv", index=False, float_format="%.4f")
    methods.to_csv(ROOT / "models" / "test_methods.csv", index=False, float_format="%.4f")
    sample = answer.assign(actual=test["price"]).sample(1500, random_state=SEED).round().astype(int)
    sample.to_csv(ROOT / "models" / "test_sample.csv", index=False)
    (ROOT / "models" / "summary.csv").write_text(
        f"listings,train,test,new_locations,inside_range\n{len(listings)},{len(train)},{len(test)},{location.iloc[test_index].nunique()},{inside:.4f}\n", encoding="utf-8")
    model.save()


if __name__ == "__main__":
    main()
