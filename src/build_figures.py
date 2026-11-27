"""Render the charts from the analysis outputs. Run from the study root.

Usage: build_images.py [OUTPUT_DIR]. Default: x-article/images.
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, "src")
from followup_new_runs import load_run

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "x-article/images")
SURFACE, INK, MUTED, GRID = "#f4f7f9", "#0b0b0b", "#52514e", "#d9dee2"
# Validated with the dataviz palette checker against a light surface.
COLORS = {"Jev": "#00769E", "Luna": "#D9480F"}
EDGES = [0.0, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.001]
BIN_LABELS = ["<0.6", "0.6", "0.7", "0.8", "0.9", "0.95", "0.99"]
BIN_MIDPOINTS = [0.55, 0.645, 0.745, 0.845, 0.92, 0.965, 0.995]
MIN_BIN_SIZE = 15

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": GRID})


def accuracy_by_bin(frame: pd.DataFrame) -> pd.DataFrame:
    bins = pd.cut(frame["confidence"], EDGES, right=False, labels=BIN_LABELS)
    table = frame.groupby(bins, observed=False)["correct"].agg(["mean", "size"])
    return table.where(table["size"] >= MIN_BIN_SIZE)


def load_panels() -> dict[str, dict[str, pd.DataFrame]]:
    panels: dict[str, dict[str, pd.DataFrame]] = {}
    halubench = {model: load_run("halubench", model).set_index("id") for model in ("jev", "luna", "opus-5.5", "sol-6.1")}
    agreed = halubench["opus-5.5"]["correct"] & halubench["sol-6.1"]["correct"]
    panels["Faithfulness check\n(typical judge task)"] = {
        "Jev": accuracy_by_bin(halubench["jev"][agreed]),
        "Luna": accuracy_by_bin(halubench["luna"][agreed]),
    }
    for title, dataset in (("Pick the correct answer\n(hard questions)", "judgebench"), ("Multi-step logic", "proofwriter")):
        frame = pd.read_csv(f"analysis/{dataset}_all_runs.csv")
        panels[title] = {
            "Jev": accuracy_by_bin(frame[frame["model"] == "jev"]),
            "Luna": accuracy_by_bin(frame[frame["model"] == "luna"]),
        }
    return panels


def draw_calibration() -> None:
    panels = load_panels()
    figure, axes = plt.subplots(1, 3, figsize=(16, 7.2), sharey=True, facecolor=SURFACE)
    positions = range(len(BIN_LABELS))
    for axis, (title, series) in zip(axes, panels.items()):
        axis.set_facecolor(SURFACE)
        axis.plot(positions, BIN_MIDPOINTS, color=MUTED, linewidth=1.5, linestyle=(0, (4, 4)), zorder=1)
        for name, table in series.items():
            axis.plot(positions, table["mean"], color=COLORS[name], linewidth=3, marker="o", markersize=9, zorder=3,
                      markeredgecolor=SURFACE, markeredgewidth=2, label=name)
            value = table["mean"].iloc[5]
            offset = 16 if name == "Jev" else -28
            axis.annotate(f"{value:.0%}", (5, value), textcoords="offset points", xytext=(0, offset), ha="center",
                          fontsize=17, fontweight="bold", color=INK)
        axis.set_title(title, loc="left", fontsize=17, color=INK, pad=14)
        axis.set_xticks(list(positions), BIN_LABELS, color=MUTED)
        axis.set_ylim(0.38, 1.06)
        axis.set_yticks([0.5, 0.75, 1.0], ["50%", "75%", "100%"], color=MUTED)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.tick_params(length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    axes[0].legend(loc="lower right", frameon=False, fontsize=16)
    axes[0].annotate("perfect\ncalibration", (1.0, BIN_MIDPOINTS[1]), textcoords="offset points", xytext=(-6, 34),
                     fontsize=12, color=MUTED, ha="center")
    figure.suptitle("When the model says 95%, how often is it right?", x=0.045, y=0.975, ha="left", fontsize=25,
                    fontweight="bold", color=INK)
    figure.text(0.045, 0.895, "Share of answers that are correct, by the confidence the model reported (bins labeled by lower edge).",
                fontsize=15, color=MUTED)
    figure.subplots_adjust(left=0.06, right=0.985, top=0.76, bottom=0.09, wspace=0.08)
    figure.savefig(OUT / "01-calibration.png", dpi=120, facecolor=SURFACE)
    plt.close(figure)


def draw_reasoning_steps() -> None:
    frame = pd.read_csv("analysis/proofwriter_all_runs.csv")
    frame = frame[frame["confidence"] >= 0.95]
    groups = {"0 or 1 reasoning steps": [0, 1], "2 to 5 reasoning steps": [2, 3, 4, 5]}
    figure, axis = plt.subplots(figsize=(12, 6.75), facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    width = 0.3
    for model_index, (name, model) in enumerate((("Jev", "jev"), ("Luna", "luna"))):
        for group_index, depths in enumerate(groups.values()):
            subset = frame[(frame["model"] == model) & frame["depth"].isin(depths)]
            num_wrong, num_total = int((~subset["correct"]).sum()), len(subset)
            x = group_index + (model_index - 0.5) * (width + 0.03)
            axis.bar(x, num_wrong / num_total, width=width, color=COLORS[name], label=name if group_index == 0 else None)
            axis.annotate(f"{num_wrong} of {num_total}", (x, num_wrong / num_total), textcoords="offset points",
                          xytext=(0, 8), ha="center", fontsize=17, fontweight="bold", color=INK)
    axis.set_xticks(range(len(groups)), list(groups), fontsize=16, color=INK)
    axis.set_ylim(0, 0.5)
    axis.set_yticks([0, 0.2, 0.4], ["0%", "20%", "40%"], color=MUTED)
    axis.grid(axis="y", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.legend(loc="upper left", frameon=False, fontsize=16)
    figure.suptitle("Wrong answers at 95% confidence or higher", x=0.06, y=0.965, ha="left", fontsize=24,
                    fontweight="bold", color=INK)
    figure.text(0.06, 0.875, "Logic questions with labels from a theorem prover, split by how many steps the proof needs.",
                fontsize=14.5, color=MUTED)
    figure.subplots_adjust(left=0.08, right=0.97, top=0.8, bottom=0.1)
    figure.savefig(OUT / "02-reasoning-steps.png", dpi=120, facecolor=SURFACE)
    plt.close(figure)


def draw_cover() -> None:
    figure = plt.figure(figsize=(15, 6), facecolor=SURFACE)
    figure.text(0.05, 0.80, "When are decision models", fontsize=44, fontweight="bold", color=INK)
    figure.text(0.05, 0.635, "confidently wrong?", fontsize=44, fontweight="bold", color=COLORS["Luna"])
    puzzle = "Charlie is round.\nIf something is round, it is quiet.\nIf something is quiet, it is big.\n\nIs Charlie big?"
    figure.text(0.05, 0.14, puzzle, fontsize=21, color=MUTED, linespacing=1.45)
    for y, name, answer in ((0.36, "Jev", "True, 100% sure"), (0.17, "Luna", "Unknown, 98% sure")):
        figure.text(0.60, y, name, fontsize=23, fontweight="bold", color=COLORS[name])
        figure.text(0.69, y, answer, fontsize=23, color=INK)
    figure.savefig(OUT / "00-cover-5x2.png", dpi=100, facecolor=SURFACE)
    plt.close(figure)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    draw_calibration()
    draw_reasoning_steps()
    draw_cover()
    print(json.dumps(sorted(path.name for path in OUT.glob("*.png"))))
