"""Rebuild the jury figures from the verified aggregate results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FixedLocator


FIGURES = Path(__file__).resolve().parent
BENCHMARK = FIGURES.parents[1] / "benchmark"
FONT = "CMU Sans Serif"
INK = "#162532"
MUTED = "#495e6d"
GRID = "#dbe4e9"
TEAL = "#006c63"
TARGET = "#9c482f"

def save(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(FIGURES / f"{name}.png", dpi=250)
    plt.close(figure)


def calibration_curve(results, modalities, variance, bold):
    main = results["models"]["donor_selected_encoder"]
    curves = (
        (main, "Multimodal pipeline", TEAL, "-", "o"),
        (modalities["clip_metadata"], "Clip metadata", MUTED, "--", None),
        (modalities["clip_metadata_plus_ecg"], "Metadata + one-lead ECG", "#9d5922", "-.", None),
        (modalities["clip_metadata_plus_eeg"], "Metadata + six-lead EEG", "#3f5e98", ":", None),
    )
    budgets = [row["ratings"] for row in main]
    figure, (axis, spread) = plt.subplots(
        2, 1, sharex=True, figsize=(7.5, 4.5), height_ratios=(2.4, 1))
    figure.subplots_adjust(left=.13, right=.97, bottom=.16, top=.80, hspace=.24)
    axis.set(xlim=(-.48, 12.48), ylim=(.95, 1.60), ylabel="Group arousal MAE (points)")
    axis.yaxis.set_major_locator(FixedLocator([1., 1.2, 1.4, 1.6]))
    axis.grid(axis="y", color=GRID, linewidth=.8)
    axis.set_axisbelow(True)
    axis.axhline(1., color=TARGET, linewidth=1.05, linestyle=(0, (5, 4)), zorder=1)
    axis.annotate("Target 1.0", (12.27, 1.), xytext=(0, 5), textcoords="offset points",
                  ha="right", va="bottom", color=TARGET, fontsize=11)
    for curve, name, color, line, mark in curves:
        axis.plot(budgets, [row["mae"] for row in curve], label=name, color=color,
                  linestyle=line, linewidth=2.1, marker=mark, markersize=4, zorder=3)
    for budget in (2, 12):
        value = main[budget]["mae"]
        axis.annotate(f"{value:.3f}", (budget, value), xytext=(0, -13),
                      textcoords="offset points", ha="center",
                      color=TEAL, fontproperties=bold, fontsize=11)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.54, .98),
                  frameon=False, ncol=2, fontsize=11.5)

    spread.set(xlabel="Early self-ratings revealed", ylabel="MAE variance\n(points²)",
               xticks=budgets, ylim=(0, .9), yticks=(0, .4, .8))
    spread.grid(axis="y", color=GRID, linewidth=.8)
    spread.set_axisbelow(True)
    spread.plot([row["ratings"] for row in variance], [row["mae_variance"] for row in variance],
                color=TEAL, linewidth=1.8, marker="o", markersize=3.5)
    spread.text(.015, .18, "Across players, multimodal setup", transform=spread.transAxes,
                fontsize=11, color=TEAL)
    figure.align_ylabels()
    save(figure, "calibration-dose")


def electrode_comparison(results, bold):
    comparison = results["paired_mae"]["54_minus_18_at_6"]
    estimate = comparison["change"]
    lower, upper = comparison["95pct"]
    sparse = results["models"]["eegpt_18_leads"][6]["mae"]
    wide = results["models"]["eegpt_54_leads"][6]["mae"]

    figure, axis = plt.subplots(figsize=(7.5, 3.71))
    figure.subplots_adjust(left=.09, right=.96, bottom=.23, top=.78)
    figure.text(.5, .89, f"18 leads  {sparse:.3f} MAE     ·     54 leads  {wide:.3f} MAE",
                ha="center", va="center", color=INK, fontsize=14, fontproperties=bold)
    axis.set(xlim=(-.035, .023), ylim=(-.72, .62), yticks=[],
             xlabel="Paired MAE change (54 minus 18 leads)")
    axis.set_xticks([-.03, -.02, -.01, 0., .01, .02])
    axis.axvline(0., color=MUTED, linewidth=1.05, linestyle=(0, (4, 4)), zorder=1)
    axis.annotate("No change", (0., .54), xytext=(5, 0), textcoords="offset points",
                  ha="left", va="center", color=MUTED, fontsize=10.5)
    axis.errorbar(estimate, 0., xerr=[[estimate - lower], [upper - estimate]],
                  fmt="o", color=TEAL, linewidth=2., markersize=7, capsize=6, zorder=3)
    interval = f"{estimate:.4f} [{lower:.4f}, {upper:+.4f}]".replace("-", "−")
    axis.annotate(interval, (estimate, 0.), xytext=(0, -19), textcoords="offset points",
                  ha="center", va="top", fontsize=13, fontproperties=bold, color=TEAL)
    axis.spines["left"].set_visible(False)
    save(figure, "electrode-comparison")


def calibration_change(results):
    contrasts = results["paired_mae"]["rating_vs_zero"]
    budgets = [row["ratings"] for row in contrasts]
    changes = [row["change"] for row in contrasts]
    lower, upper = zip(*(row["simultaneous_95pct"] for row in contrasts), strict=True)

    figure, axis = plt.subplots(figsize=(7.5, 3.2))
    figure.subplots_adjust(left=.14, right=.97, bottom=.22, top=.93)
    axis.set(xlabel="Early self-ratings revealed", ylabel="MAE change vs. zero ratings",
             xlim=(.65, 12.35), xticks=budgets)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=.8)
    axis.axhline(0, color=MUTED, linewidth=1.1, linestyle=(0, (5, 4)))
    axis.fill_between(budgets, lower, upper, color=TEAL, alpha=.16, label="Simultaneous 95% intervals")
    axis.plot(budgets, changes, color=TEAL, linewidth=1.9, marker="o", markersize=4)
    axis.legend(loc="upper right", frameon=False, fontsize=11)
    save(figure, "calibration-change")


def cross_day_curve(results):
    budgets = results["protocol"]["shots"]
    figure, axis = plt.subplots(figsize=(7.5, 3.65))
    figure.subplots_adjust(left=.12, right=.97, bottom=.22, top=.80)
    axis.set(xlabel="Day 1 self-ratings revealed", ylabel="Arousal MAE (points)",
             xlim=(-.28, 12.28), ylim=(1.1, 1.75), xticks=budgets)
    axis.yaxis.set_major_locator(FixedLocator([1.2, 1.4, 1.6]))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=.8)
    styles = ((TEAL, "-", "o"), ("#3f5e98", "-", "s"), ("#9d5922", "--", "^"))
    for (day, metrics), (color, line, mark) in zip(results["by_day"].items(), styles, strict=True):
        axis.plot(budgets, metrics["mae"]["eegpt_54_leads"],
                  label=f"Day {day} ({metrics['ids']} IDs)", color=color, linestyle=line,
                  marker=mark, linewidth=1.8, markersize=4)
    axis.legend(loc="lower center", bbox_to_anchor=(.50, 1.04), frameon=False, ncol=3, fontsize=11)
    figure.savefig(FIGURES / "cross-day.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, help="Directory containing the CMU Sans Serif fonts")
    args = parser.parse_args()
    if args.font_dir:
        for path in sorted(args.font_dir.glob("cmun*.ttf")):
            font_manager.fontManager.addfont(path)
    regular = Path(font_manager.findfont(FONT, fallback_to_default=False))
    bold_path = regular.with_name("cmunsx.ttf")
    if regular.suffix.lower() != ".ttf" or not bold_path.is_file():
        parser.error("Use the TrueType CMU Sans Serif fonts for PDF embedding.")
    bold = font_manager.FontProperties(fname=bold_path)
    results = json.loads((BENCHMARK / "reference-results.json").read_text())
    modalities = json.loads((BENCHMARK / "reference-modality.json").read_text())["models"]
    variance = json.loads((BENCHMARK / "calibration-variance.json").read_text())
    cross_day = json.loads((BENCHMARK / "cross-day-full-results.json").read_text())
    with plt.rc_context({
        "font.family": FONT,
        "font.size": 12,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelpad": 8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
    }):
        calibration_curve(results, modalities, variance["models"]["donor_selected_encoder"], bold)
        electrode_comparison(results, bold)
        calibration_change(results)
        cross_day_curve(cross_day)


if __name__ == "__main__":
    main()
