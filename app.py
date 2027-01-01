"""Web app. Start it with: python -m uvicorn app:app"""

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rent_prices.data import AMENITIES, ROOT
from rent_prices.service import NoListingsNearby, compare_cities, estimate

app = FastAPI(title="Apartment Rent Prediction")


class Home(BaseModel):
    """The apartment in the form. FastAPI answers with an error if a value is outside these limits."""

    square_feet: int = Field(ge=150, le=6000)
    bedrooms: int = Field(ge=0, le=9)
    bathrooms: float = Field(ge=1, le=7)
    cats: bool = False
    dogs: bool = False
    amenities: list[Literal[tuple(AMENITIES)]] = []

    def features(self) -> dict:
        """The model needs one 0 or 1 column for each amenity."""
        home = self.model_dump(exclude={"amenities"})
        return home | {name: name in self.amenities for name in AMENITIES}


class HomeAtPoint(Home):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


@app.post("/api/cities")
def cities(home: Home) -> list[dict]:
    """Rent of the same apartment in every city."""
    return compare_cities(home.features())


@app.post("/api/estimate")
def estimate_at_point(home: HomeAtPoint) -> dict:
    """Rent, range, effects and similar listings at one point of the map."""
    apartment = home.features()
    latitude, longitude = apartment.pop("latitude"), apartment.pop("longitude")
    try:
        return estimate(apartment, latitude, longitude)
    except NoListingsNearby:
        raise HTTPException(404, "There are no listings near this point.") from None


# The web page. This line must stay last, because it answers every other address.
app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
