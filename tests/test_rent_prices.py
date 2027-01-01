import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import Home, app
from rent_prices.data import AMENITIES, FEATURES, clean, distance_km, load_listings, places
from rent_prices.model import RentModel, nearby_listings
from train import errors, usual_rent

HOME = {"square_feet": 850, "bedrooms": 2, "bathrooms": 1, "cats": True, "amenities": ["parking", "gym"]}
DENVER = {"latitude": 39.74, "longitude": -104.99}
client = TestClient(app)


def table_row(**changes):
    return Home(**{**HOME, **changes}).features() | DENVER


@pytest.fixture(scope="module")
def listings():
    return load_listings()


def raw(**changes):
    row = {
        "category": "housing/rent/apartment", "price_type": "Monthly", "price": 1200.0, "square_feet": 800, "bedrooms": 2.0, "bathrooms": 1.0,
        "cityname": "Denver", "state": "CO", "latitude": 39.74, "longitude": -104.99, "time": 1577360355, "pets_allowed": "Cats,Dogs", "amenities": "AC,Gym",
    }
    return {**row, **changes}


def test_cleaning():
    table = clean(pd.DataFrame([
        raw(), raw(time=1577360000), raw(price_type="Weekly"), raw(price=float("nan")), raw(state="HI"),
        raw(square_feet=50_000), raw(price=1300.0, pets_allowed=None, amenities=None, bathrooms=float("nan")),
    ]))
    assert sorted(table["price"]) == [1200, 1300]
    first, second = (table[table["price"] == price].iloc[0] for price in (1200, 1300))
    assert first[["cats", "dogs", "gym", "air_conditioning", "pool"]].tolist() == [1, 1, 1, 1, 0]
    assert second[["cats", "gym", "bathrooms"]].tolist() == [0, 0, 1]
    assert first["month"] == "2019-12"


def test_listings_are_complete(listings):
    assert listings.notna().all().all()
    assert set(FEATURES) <= set(listings)
    assert not listings.duplicated(["latitude", "longitude", "price", "square_feet", "bedrooms", "bathrooms"]).any()


def test_same_building_is_one_place():
    table = pd.DataFrame({"latitude": [1.0, 1.0, 2.0], "longitude": [5.0, 5.0, 5.0]})
    numbers = places(table)
    assert numbers[0] == numbers[1] != numbers[2]


def test_distance():
    assert distance_km(40.7128, -74.0060, 34.0522, -118.2437) == pytest.approx(3936, abs=5)  # New York to Los Angeles


def test_usual_rent_uses_the_state_for_new_cities():
    train = pd.DataFrame({"city": ["A", "A", "B"], "state": "X", "bedrooms": 1, "price": [100, 200, 600]})
    test = pd.DataFrame({"city": ["A", "C"], "state": "X", "bedrooms": 1, "price": [0, 0]})
    assert usual_rent(train, test).tolist() == [150, 200]


def test_errors():
    assert errors(pd.Series([100.0, 200.0]), pd.Series([110.0, 180.0]))["mape"] == pytest.approx(10)


@pytest.mark.parametrize("name,values", [("square_feet", range(300, 3001, 100)), ("bathrooms", [1, 1.5, 2, 2.5, 3, 4])])
def test_larger_home_is_never_cheaper(name, values):
    homes = pd.DataFrame([table_row(**{name: value}) for value in values])
    assert (RentModel.load().predict(homes)["rent"].diff().dropna() >= -0.01).all()


def test_effects_multiply_to_the_rent():
    result = RentModel.load().explain(table_row())
    product = result.average
    for effect in result.effects.values():
        product *= 1 + effect
    assert product == pytest.approx(result.rent, rel=1e-3)
    assert set(result.effects) == {"square_feet", "bedrooms", "bathrooms", "location", "pets", "amenities"}


def test_empty_area_has_no_similar_listings(listings):
    assert nearby_listings(listings, {**table_row(), "latitude": 47.5, "longitude": -108.0}).empty


def test_cities_for_the_map():
    answer = client.post("/api/cities", json=HOME)
    assert answer.status_code == 200
    cities = {(city["city"], city["state"]): city["rent"] for city in answer.json()}
    assert len(cities) > 400
    assert cities["San Francisco", "CA"] > 2 * cities["Wichita", "KS"]


def test_estimate_at_a_point():
    answer = client.post("/api/estimate", json=HOME | DENVER).json()
    assert answer["low"] < answer["rent"] < answer["high"]
    assert len(answer["similar_listings"]) == 5
    assert all(listing["city"] == "Denver" for listing in answer["similar_listings"])


def test_point_in_the_sea_gives_a_message():
    answer = client.post("/api/estimate", json=HOME | {"latitude": 30, "longitude": -60})
    assert answer.status_code == 404
    assert "no listings" in answer.json()["detail"]


@pytest.mark.parametrize("change", [{"square_feet": 20}, {"bedrooms": "two"}, {"bathrooms": None}, {"amenities": ["garden"]}])
def test_wrong_input_is_refused(change):
    assert client.post("/api/cities", json={**HOME, **change}).status_code == 422


def test_page_offers_every_amenity():
    page = client.get("/").text
    for name in AMENITIES:
        assert f'value="{name}"' in page


def test_every_amenity_is_known_to_the_model():
    assert set(AMENITIES) <= set(FEATURES)
