"""Numbers and figures used in the talk that no earlier step reports.

Reads data/clean/wide_final_split.parquet, results/metrics/<model>.json and
results/predictions/<model>.parquet (steps 5, 7-10 in scripts/), so those steps must have run.
Writes presentation/talk_numbers.md and, in presentation/figures/, failure_case.png,
talk_mae.png and talk_robustness.png.

Usage:  uv run python presentation/scripts/talk_numbers.py   (run_all.py also runs it, last)

  1. Measured vs filled: how many NIMAP values are real readings and how many were filled in.
  2. Onset: the patient is at or above 65 mmHg now and below it an hour later. How many of
     these does each model warn of, and how large a change does it forecast?
  3. Forecast error by how far the pressure actually moved in the hour.
  4. A 95% interval for each model's MAE and for its gain over LOCF, by resampling test patients.
  5. One test patient whose drop every model missed (failure_case.png).
  6. The two result figures of the talk, one panel each (talk_mae.png, talk_robustness.png).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRESENTATION = Path(__file__).resolve().parents[1]  # the presentation/ folder
FIGURES = PRESENTATION / "figures"
sys.path.insert(0, str(PRESENTATION.parent / "scripts"))  # common.py is shared with the pipeline scripts

from common import CLEAN, RESULTS, SEED, THRESHOLD, load_measured

# file name -> label. Same names and order as 11_compare_models.py.
MODELS = {
    "locf": "LOCF (trivial baseline)",
    "xgboost": "XGBoost",
    "gru_d": "GRU-D",
    "neural_ode_plain": "Neural ODE (plain)",
    "neural_ode_stable": "Neural ODE (stability-aware)",
}
# Line colours, the same as in 11_compare_models.py. Plotted in this order, neighbouring colours stay distinct.
COLORS = {"neural_ode_stable": "#2a78d6", "neural_ode_plain": "#eb6834", "xgboost": "#1baf7a", "locf": "#eda100",
          "gru_d": "#e87ba4"}
MAIN_MODEL = "neural_ode_stable"
# Test patient picked by hand for the figure: 17 steady hours, then a drop that lasts.
EXAMPLE_PATIENT = 146767
BOOTSTRAP_SAMPLES = 2000
INK, INK_SOFT, MUTED, GRID, AXIS, BLUE, GRAY = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#2a78d6", "#a3a8a6"


def new_axes(figsize: tuple):
    """A white figure sized for a slide: no frame, light axis, no tick marks."""
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    ax.set_axisbelow(True)
    return fig, ax


def markdown_table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def measured_vs_filled() -> str:
    df = pd.read_parquet(CLEAN / "wide_final_split.parquet", columns=["RecordID", "time_hours", "NIMAP", "NIMAP_is_measured"])
    measured = df["NIMAP_is_measured"] == 1
    filled = (df["NIMAP_is_measured"] == 0) & df["NIMAP"].notna()
    last_reading = df["time_hours"].where(measured).groupby(df["RecordID"]).transform("max")
    carried = filled & (df["time_hours"] > last_reading)
    rows = [
        ["Real sensor readings (flag = 1)", f"{measured.sum():,}"],
        ["Filled between two readings (flag = 0)", f"{(filled & ~carried).sum():,}"],
        ["Filled after the last reading, carried forward (flag = 0)", f"{carried.sum():,}"],
        ["Empty: before the first reading, or no reading at all", f"{df['NIMAP'].isna().sum():,}"],
        ["Patient time points in total", f"{len(df):,}"],
    ]
    return markdown_table(["NIMAP value at a patient time point", "Count"], rows)


def onset_table(preds: dict) -> str:
    rows = []
    for name, p in preds.items():
        onset = p[(p["current"] >= THRESHOLD) & (p["target"] < THRESHOLD)]
        warned = (onset["pred"] < THRESHOLD).sum()
        rows.append([MODELS[name], f"{len(onset):,}", f"{warned:,}", f"{warned / len(onset):.1%}",
                     f"{(onset['pred'] - onset['current']).mean():+.1f}", f"{(onset['target'] - onset['current']).mean():+.1f}"])
    return markdown_table(["Model", "Onset events", "Warned (forecast < 65)", "Share warned",
                           "Mean forecast change (mmHg)", "Mean actual change (mmHg)"], rows)


def error_by_change_table(preds: dict) -> str:
    """MAE in three groups of pairs: the pressure barely moved, moved somewhat, moved a lot."""
    groups = {"under 5 mmHg": (0, 5), "5 to 15 mmHg": (5, 15), "15 mmHg or more": (15, np.inf)}
    first = next(iter(preds.values()))
    change = (first["target"] - first["current"]).abs()
    header = ["Model"] + [f"Actual change {label} ({change.between(lo, hi, inclusive='left').sum():,} pairs)"
                          for label, (lo, hi) in groups.items()]
    rows = []
    for name, p in preds.items():
        error = (p["pred"] - p["target"]).abs()
        rows.append([MODELS[name]] + [f"{error[change.between(lo, hi, inclusive='left')].mean():.2f}" for lo, hi in groups.values()])
    return markdown_table(header, rows)


def bootstrap_table(preds: dict) -> str:
    """Resample test patients (not pairs: one patient's pairs are not independent)."""
    rng = np.random.default_rng(SEED)
    first = next(iter(preds.values()))
    _, patient = np.unique(first["RecordID"].to_numpy(), return_inverse=True)
    n_patients = patient.max() + 1
    pairs_per_patient = np.bincount(patient)
    error_per_patient = {name: np.bincount(patient, weights=(p["pred"] - p["target"]).abs().to_numpy()) for name, p in preds.items()}

    draws = rng.integers(0, n_patients, size=(BOOTSTRAP_SAMPLES, n_patients))
    n_pairs = pairs_per_patient[draws].sum(axis=1)
    mae = {name: errors[draws].sum(axis=1) / n_pairs for name, errors in error_per_patient.items()}

    def interval(values) -> str:
        low, high = np.percentile(values, [2.5, 97.5])
        return f"{low:.2f} to {high:.2f}"

    rows = [[MODELS[name], interval(mae[name]),
             "-" if name == "locf" else interval(mae["locf"] - mae[name]),
             "-" if name == "neural_ode_plain" else interval(mae[name] - mae["neural_ode_plain"])] for name in preds]
    return markdown_table(["Model", "MAE, 95% interval (mmHg)", "Gain over LOCF, 95% interval (mmHg)",
                           "MAE minus plain Neural ODE, 95% interval (mmHg)"], rows) + (
        f"\n\n{BOOTSTRAP_SAMPLES:,} resamples of the {n_patients:,} test patients, seed {SEED}. "
        "The intervals cover the choice of test patients only; each model was trained once, with one seed.")


def failure_case(preds: dict) -> str:
    """Plot one patient's readings against the main model's forecasts, and describe the worst miss."""
    readings = load_measured()
    readings = readings[(readings["RecordID"] == EXAMPLE_PATIENT) & readings["NIMAP"].notna()]
    forecasts = preds[MAIN_MODEL][preds[MAIN_MODEL]["RecordID"] == EXAMPLE_PATIENT]
    onset = forecasts[(forecasts["current"] >= THRESHOLD) & (forecasts["target"] < THRESHOLD)]
    miss = onset.loc[(onset["pred"] - onset["target"]).idxmax()]

    fig, ax = new_axes((6.0, 3.3))
    ax.grid(axis="y", color=GRID, linewidth=0.8)

    marker = {"marker": "o", "markersize": 5.5, "markeredgecolor": "white", "markeredgewidth": 1.2, "linewidth": 2}
    ax.plot(readings["time_hours"], readings["NIMAP"], color=INK_SOFT, label="Measured NIMAP", **marker)
    ax.plot(forecasts["target_hour"], forecasts["pred"], color=BLUE, label="Forecast made one hour earlier", **marker)
    ax.axhline(THRESHOLD, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(readings["time_hours"].min(), THRESHOLD - 1.5, f"{THRESHOLD:g} mmHg: hypotension below this line",
            va="top", ha="left", fontsize=9.5, color=INK_SOFT)

    # The worst missed drop: forecast and reading for the same hour, joined by a line.
    ax.plot([miss["target_hour"]] * 2, [miss["target"], miss["pred"]], color=INK, linewidth=1)
    ax.annotate(f"Forecast {miss['pred']:.0f}", (miss["target_hour"], miss["pred"]), xytext=(8, 8),
                textcoords="offset points", fontsize=10, color=INK, fontweight="bold")
    ax.annotate(f"Measured {miss['target']:.0f}", (miss["target_hour"], miss["target"]), xytext=(-8, -4),
                textcoords="offset points", fontsize=10, color=INK, fontweight="bold", ha="right", va="top")

    ax.set_xlabel("Hours since ICU admission", fontsize=10, color=INK_SOFT)
    ax.set_ylabel("NIMAP (mmHg)", fontsize=10, color=INK_SOFT)
    ax.set_ylim(40, 110)
    ax.legend(loc="lower left", fontsize=9.5, frameon=False, labelcolor=INK_SOFT)
    fig.tight_layout()
    fig.savefig(FIGURES / "failure_case.png", dpi=200)
    plt.close(fig)

    others = ", ".join(f"{MODELS[name]} {p.loc[miss.name, 'pred']:.0f}" for name, p in preds.items() if name != MAIN_MODEL)
    after = readings[(readings["time_hours"] > miss["target_hour"]) & (readings["time_hours"] <= miss["target_hour"] + 6)]
    return (f"Test patient {EXAMPLE_PATIENT}, picked by hand. At hour {miss['time_hours']:.1f} the reading is "
            f"{miss['current']:.0f} mmHg and the {MODELS[MAIN_MODEL]} forecasts {miss['pred']:.0f} mmHg for an hour later. "
            f"The reading an hour later is {miss['target']:.0f} mmHg, and the next {len(after)} readings over six hours "
            f"average {after['NIMAP'].mean():.0f} mmHg. Forecasts of the other models for the same hour: {others}. "
            "Figure: `figures/failure_case.png`.")


def figure_mae(metrics: dict) -> None:
    """Test MAE of every model. The trivial baseline is the gray bar."""
    fig, ax = new_axes((5.4, 2.6))
    values = [metrics[name]["test"]["mae"] for name in MODELS]
    ax.barh(range(len(MODELS)), values, height=0.42, color=[GRAY if name == "locf" else BLUE for name in MODELS])
    for y, value in enumerate(values):
        ax.text(value, y, f"  {value:.2f}", va="center", ha="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_yticks(range(len(MODELS)), list(MODELS.values()))
    ax.tick_params(axis="y", labelsize=10.5, labelcolor=INK_SOFT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.18)
    ax.xaxis.set_visible(False)  # every bar carries its value
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    fig.tight_layout()
    fig.savefig(FIGURES / "talk_mae.png", dpi=200)
    plt.close(fig)


def spread(values: list, gap: float) -> list:
    """Move label heights apart so that no two are closer than `gap`."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for prev, cur in zip(order, order[1:]):
        placed[cur] = max(placed[cur], placed[prev] + gap)
    return placed


def figure_robustness(metrics: dict) -> None:
    """Test MAE of every model as more of each patient's time points are removed."""
    fig, ax = new_axes((5.75, 3.3))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    shares = [0, 30, 50]
    ends = []
    for name, colour in COLORS.items():
        maes = [metrics[name]["robustness"][c]["mae"] for c in ("clean", "drop_30", "drop_50")]
        ax.plot(shares, maes, color=colour, linewidth=2, marker="o", markersize=6.5, markeredgecolor="white",
                markeredgewidth=1.5, solid_capstyle="round", label=MODELS[name])
        ends.append(maes[-1])
    # Value at the right end of every line; the two Neural ODEs, which the slide is about, in bold.
    for name, end, height in zip(COLORS, ends, spread(ends, gap=0.17)):
        ax.plot([50.9, 52.3], [end, height], color=AXIS, linewidth=0.8)
        ax.text(52.8, height, f"{end:.2f}", va="center", fontsize=10, color=INK,
                fontweight="bold" if name.startswith("neural_ode") else "normal")
    ax.set_xticks(shares, ["None removed", "30% removed", "50% removed"])
    ax.set_xlim(-4, 59)
    ax.set_ylabel("Test MAE (mmHg)", fontsize=10, color=INK_SOFT)
    ax.legend(loc="upper left", fontsize=9.5, frameon=False, labelcolor=INK_SOFT)
    fig.tight_layout()
    fig.savefig(FIGURES / "talk_robustness.png", dpi=200)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    preds = {name: pd.read_parquet(RESULTS / "predictions" / f"{name}.parquet") for name in MODELS}
    metrics = {name: json.loads((RESULTS / "metrics" / f"{name}.json").read_text()) for name in MODELS}
    figure_mae(metrics)
    figure_robustness(metrics)
    text = "\n\n".join([
        "# Numbers used in the talk",
        "Held-out test set, one-hour-ahead NIMAP forecast. Regenerate with `uv run python run_all.py`.",
        "## Measured and filled NIMAP values in the wide table",
        measured_vs_filled(),
        "The models read only the real sensor readings.",
        f"## Onset: at or above {THRESHOLD:g} mmHg now, below it an hour later",
        onset_table(preds),
        "## Forecast error (MAE, mmHg) by how far the pressure actually moved",
        error_by_change_table(preds),
        "## How certain the forecast-error numbers are",
        bootstrap_table(preds),
        "## Failure case",
        failure_case(preds),
    ]) + "\n"
    (PRESENTATION / "talk_numbers.md").write_text(text)
    print(text)
    print(f"Saved {PRESENTATION / 'talk_numbers.md'} and, in {FIGURES}, failure_case.png, talk_mae.png and talk_robustness.png")


if __name__ == "__main__":
    main()
