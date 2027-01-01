"""Create data/listings.csv.gz from the original file of the UCI repository.

    python prepare.py data/raw/apartments_for_rent_classified_100K.csv
"""

import sys

import pandas as pd

from rent_prices.data import LISTINGS_FILE, clean


def main(path: str) -> None:
    raw = pd.read_csv(path, sep=";", encoding="cp1252", na_values=["null"], low_memory=False)
    listings = clean(raw, report=print)
    LISTINGS_FILE.parent.mkdir(exist_ok=True)
    listings.to_csv(LISTINGS_FILE, index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
