"""Draw the model results for the README."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from rent_prices.data import ROOT

BLUE, GREY = "#1f5f8b", "#a9b6bf"
DOLLARS = FuncFormatter(lambda value, _: f"${value:,.0f}")


def model_results() -> None:
    results, methods = (pd.read_csv(ROOT / "models" / f"{name}.csv") for name in ("results", "test_methods"))
    sample = pd.read_csv(ROOT / "models" / "test_sample.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, names, values, strong, title in (
        (axes[0], results["model"], results["mape"], "XGBoost", "Average error at new locations"),
        (axes[1], methods["test"], methods["mape"], "New location", "The same model with three test methods"),
    ):
        bars = ax.barh(names, values, color=[BLUE if name == strong else GREY for name in names])
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.invert_yaxis()
        ax.set(title=title, xlim=(0, 1.2 * values.max()), xlabel="MAPE (%)")
    axes[2].scatter(sample["actual"], sample["rent"], s=8, color=BLUE, alpha=0.35)
    axes[2].plot([0, 6000], [0, 6000], color="#c2662d", linestyle="--")
    axes[2].set(title="1,500 of the test listings", xlabel="Real rent", ylabel="Estimated rent", xlim=(0, 6000), ylim=(0, 6000), xticks=range(0, 6001, 2000))
    axes[2].xaxis.set_major_formatter(DOLLARS)
    axes[2].yaxis.set_major_formatter(DOLLARS)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "docs" / "results.png", dpi=120)


if __name__ == "__main__":
    (ROOT / "docs").mkdir(exist_ok=True)
    model_results()
