"""Render the measured synthetic loopback comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = json.loads(args.report.read_text(encoding="utf-8"))["runs"]
    direct, gateway = (runs[variant]["summary"] for variant in ("direct", "via_gateway"))
    if not direct["successes"] or not gateway["successes"]:
        raise ValueError("The comparison requires a successful stream on both paths.")
    color = ("#197c79", "#394b9a")
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.1), facecolor="#f8fafc")
    fig.subplots_adjust(left=.105, right=.965, bottom=.234, top=.72, wspace=.37)
    fig.text(.055, .92, "Gateway stream delivery", fontsize=23, fontweight="bold", color="#152536")
    fig.text(.055, .843, "Measured localhost HTTP with one synthetic SSE fixture",
             fontsize=12, color="#374151")
    labels = ("Direct upstream", "Via gateway")
    for panel, key, title in zip(ax, ("first_content_ms", "end_to_end_ms"),
                                ("Time to first visible text", "End-to-end latency")):
        panel.set_facecolor("#f8fafc")
        for index, report in enumerate((direct, gateway)):
            stats = report[key]
            panel.barh(index, stats["median"], height=.46, color=color[index])
            panel.scatter(stats["p95"], index, marker="|", s=235, linewidths=2, color="#152536", zorder=3)
            panel.text(stats["median"] * .94, index, f'{stats["median"]:.0f} ms',
                       ha="right", va="center", fontsize=10, color="white")
        panel.set_xlim(0, max(report[key]["p95"] for report in (direct, gateway)) * 1.27)
        panel.set_yticks((0, 1), labels)
        panel.set_xlabel("Milliseconds")
        panel.set_title(title, fontsize=12, fontweight="semibold")
        panel.invert_yaxis()
        panel.grid(axis="x", alpha=.17)
        panel.set_axisbelow(True)
        for spine in panel.spines.values():
            spine.set_visible(False)
        panel.tick_params(axis="both", length=0)
    fig.legend(handles=[
        Line2D([0], [0], color="#394b9a", lw=6, label="Median"),
        Line2D([0], [0], marker="|", color="#152536", linestyle="None",
               markersize=12, markeredgewidth=2, label="95th percentile"),
    ], loc="lower left", bbox_to_anchor=(.050, .074), frameon=False, ncol=2)
    fig.text(.055, .057,
             f'Completed streams: {direct["successes"]}/{direct["requests"]} direct, '
             f'{gateway["successes"]}/{gateway["requests"]} via gateway. '
             'The fixture contains no model inference.',
             fontsize=9.2, color="#374151")
    fig.savefig(args.output, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
