# Apartment Rent Prediction

[![CI](https://github.com/sedanurpeker/apartment-rent-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/sedanurpeker/apartment-rent-prediction/actions/workflows/ci.yml)

Estimates the monthly rent of an apartment in the United States, explains the estimate and compares the same apartment in 510 cities. Trained on 84,196 rental listings from December 2018 to December 2019.

![Map with the estimated rent of the same apartment in 510 cities](docs/app.png)

## Results

The test has 17,313 listings at 1,466 locations that were not used for training.

| Model | Average error (MAPE) | Median error | Average error in dollars |
|---|---|---|---|
| Usual rent of the city (no machine learning) | 22.2% | 16.8% | $333 |
| Ridge regression | 21.2% | 16.6% | $332 |
| Random Forest | 14.9% | 11.4% | $234 |
| **XGBoost** | **14.6%** | **11.3%** | **$228** |

91.8% of the test homes were inside the 90% rent range.

## The test method matters

The 84,196 listings are at only 7,327 locations, because many of them are flats in the same building or area. A random split puts flats of one building in both the training and the test data, and the model looks better than it is.

| Test | Average error |
|---|---|
| Random listings | 12.2% |
| **New location (used here)** | **14.6%** |
| New city | 15.9% |

![Model errors, test methods and estimated rents](docs/results.png)

## Cleaning the data

| Problem | Listings removed |
|---|---|
| Repeated listings | 14,616 |
| Price, location or bedrooms missing | 426 |
| Impossible or extreme values, such as 50,000 sq ft | 100 |
| Alaska and Hawaii (too few listings) | 89 |
| Not a monthly apartment rent | 65 |

About half of the original listing texts contain a dollar amount and one in five contains the exact rent. The model therefore does not use the texts.

## How it works

1. **Features:** size, bedrooms, bathrooms, coordinates, pets and 21 amenities.
2. **Model:** XGBoost predicts the logarithm of the rent. A larger home is never cheaper when everything else is the same.
3. **Range:** the limits come from the errors at new locations in 5-fold cross-validation.
4. **Explanation:** TreeSHAP splits the estimate into the effects of location, size, rooms, amenities and pets.

## Web app

Describe an apartment in the form, and the map shows its estimated rent in every city. Cities above the budget become pale. A click on a city or any other point shows the rent range, the effects and similar listings.

| Details of a city | Dark mode |
|---|---|
| ![Estimated rent, effects and similar listings in West Valley City](docs/details.png) | ![The same page in dark mode](docs/dark.png) |

| File | Content |
|---|---|
| `app.py` | FastAPI with two addresses: `/api/cities` and `/api/estimate` |
| `rent_prices/` | Cleaning, model and the answers for the web app |
| `web/` | The page: one HTML, one CSS and one JavaScript file, and the Leaflet map library |
| `train.py` | Compares the models and saves the best one |

## Run locally

Requires Python 3.11 or later. The commands are for Windows Command Prompt.

```bash
git clone https://github.com/sedanurpeker/apartment-rent-prediction.git
cd apartment-rent-prediction
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app:app
```

Open http://127.0.0.1:8000 in the browser. The API documentation is at http://127.0.0.1:8000/docs.

To train the model again and run the tests:

```bash
pip install -r requirements-dev.txt
python train.py
python -m pytest
```

The cleaned listings are in `data/listings.csv.gz`. To create this file again, download the original data and run `python prepare.py` with the path of the 100K file.

## Limitations

- The rents are from 2018 and 2019. They are not today's rents.
- Advertised rents can differ from the rents that people pay.
- Many coordinates show the area and not the exact building.
- The listings do not include the age or condition of the building.
- The effects explain the model and do not prove a cause.

## Data

[Apartment for Rent Classified](https://archive.ics.uci.edu/dataset/555/apartment+for+rent+classified), UCI Machine Learning Repository, 2019, [doi.org/10.24432/C5X623](https://doi.org/10.24432/C5X623), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The listings were cleaned and the texts and addresses were removed.

Map: [Leaflet](https://leafletjs.com) and [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.

## AI assistance

AI tools were used for the interface design and for parts of the code.

## License

The code is licensed under [MIT](LICENSE).
