"""The effective FOV of every sampled frame of a video over time, from `shot2fov VIDEO --json`.

usage: uv run --with matplotlib python tools/plot_video.py RESULT.json OUT.png [--events LOG.json] [--offset 0.3]

LOG.json (optional): [["sprint", seconds], ["stop", seconds], ...] as written by the capture scripts,
shaded as the times the player really sprinted; --offset moves them onto the video's clock.
"""

import argparse
import json

import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#9a9a9a", "#333333"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result")
    ap.add_argument("out")
    ap.add_argument("--events")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--reference", type=int, help="draw this setting and its sprinting FOV instead of the combined answer")
    ap.add_argument("--title", help="title instead of the combined answer")
    ap.add_argument("--plain", action="store_true", help="colour frames by determined or not, not by effect")
    ap.add_argument("--levels", help="draw these FOVs as reference lines (comma-separated) instead of setting and sprinting")
    ap.add_argument("--ylim", help="y range, lo,hi")
    a = ap.parse_args()
    d = json.load(open(a.result))
    comb = d["combined"][0]
    setting = a.reference or comb["settings"][0]["setting"]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    if a.events:
        ev, start = json.load(open(a.events)), None
        for name, t in ev:
            if name == "sprint":
                start = t
            elif start is not None:
                ax.axvspan(start + a.offset, t + a.offset, color=ORANGE, alpha=0.10, lw=0)
                start = None
    levels = ([(float(v), f"{float(v):g}") for v in a.levels.split(",")] if a.levels else
              [(setting, f"setting {setting}"), (setting * 1.15, f"{setting} x 1.15 (sprinting)")])
    for level, label in levels:
        ax.axhline(level, color=INK, lw=0.8, ls=(0, (4, 3)), alpha=0.6)
        ax.text(0.2, level + 0.25, label, color=INK, fontsize=8, alpha=0.8)
    groups = {"no effect": (BLUE, "no effect"), "sprinting": (ORANGE, "sprinting"), None: (GREY, "not determined")}
    for key, (col, label) in groups.items():
        if a.plain:
            pts = [p for p in d["pictures"] if "fov" in p and p["determined"] == (key is not None)]
            label = "determined" if key is not None else label
            if key == "sprinting":
                continue
        else:
            pts = [p for p in d["pictures"] if "fov" in p and p.get("effect_in_combination") == key]
        t = [float(p["picture"].rsplit(" at ", 1)[1].split()[0]) for p in pts]
        f = [p["fov"] for p in pts]
        err = [[p["fov"] - p["fov_low"] for p in pts], [p["fov_high"] - p["fov"] for p in pts]]
        hollow = key is None
        ax.errorbar(t, f, yerr=err, fmt="o", ms=5, color=col, mfc="white" if hollow else col, mew=1.2, elinewidth=1,
                    capsize=0, label=f"{label} ({len(pts)})", zorder=3)
    lo = min(p["fov_low"] for p in d["pictures"] if "fov" in p)
    hi = max(p["fov_high"] for p in d["pictures"] if "fov" in p)
    ax.set_ylim(*(map(float, a.ylim.split(",")) if a.ylim else (max(lo, setting - 6) - 0.5, min(hi, setting * 1.15 + 6) + 0.5)))
    ax.set_xlabel("time in the video (s)")
    ax.set_ylabel("effective vertical FOV (degrees)")
    ax.set_title(a.title or f"Every frame measured on its own; all combined: FOV setting {setting} "
                 f"({comb['settings'][0]['probability']:.0%}), measured as {comb['setting_measured']:.2f}",
                 fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    if a.events:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.15, lw=0))
        labels.append("really sprinting")
    ax.legend(handles, labels, loc="center right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
