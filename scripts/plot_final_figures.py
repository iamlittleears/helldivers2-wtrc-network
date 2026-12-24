from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"
RES_DIR = REPO_ROOT / "results" / "cross_faction"
FIG_DIR = RES_DIR / "figures"

FACTIONS = ["Terminids", "Automatons", "Illuminate"]
FAC_LABELS = {
    "Terminids": "Faction 1",
    "Automatons": "Faction 2",
    "Illuminate": "Faction 3",
}
FAC_COLORS = {
    "Terminids": "#D97706",
    "Automatons": "#DC2626",
    "Illuminate": "#7C3AED",
    "Core/SuperEarth": "#0284C7",
    "Core/Unassigned": "#94A3B8",
}
FAC_LIGHT = {
    "Terminids": "#FDE68A",
    "Automatons": "#FECACA",
    "Illuminate": "#DDD6FE",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12.0,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.2,
    "xtick.labelsize": 11.4,
    "ytick.labelsize": 11.4,
    "legend.fontsize": 10.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_map_data():
    nodes: dict[int, dict] = {}
    with (PROC_DIR / "faction_nodes.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pid = int(row["planet_id"])
            nodes[pid] = {
                "planet_id": pid,
                "pos_x": float(row["pos_x"]) if row["pos_x"] else np.nan,
                "pos_y": float(row["pos_y"]) if row["pos_y"] else np.nan,
                "faction": row["faction_subnetwork"],
                "deg_api": int(row["deg_current_api"]),
                "is_narrative": int(row["is_narrative_t12"]),
                "mo_count": int(row["mo_count_t12"]),
            }
    edges_api: list[tuple[int, int]] = []
    with (PROC_DIR / "static_edges.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["in_current_api"] == "True":
                edges_api.append((int(row["u"]), int(row["v"])))
    return nodes, edges_api


def load_wtrc_timeseries():
    with (RES_DIR / "wtrc_results.json").open("r", encoding="utf-8") as fh:
        meta = json.load(fh)["metadata"]
    series: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    raw: dict[tuple[str, int], list[dict]] = defaultdict(list)
    with (RES_DIR / "wtrc_daily_timeseries.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            k = int(row["threshold"].split(">")[1])
            raw[(row["faction"], k)].append(row)
    for key, rows in raw.items():
        rows.sort(key=lambda r: int(r["day"]))
        series[key] = {
            "days": np.array([int(r["day"]) for r in rows], dtype=float),
            "wtrc_t": np.array([float(r["wtrc_t"]) for r in rows], dtype=float),
            "own": np.array([int(r["is_own_non_global"]) == 1 for r in rows], dtype=bool),
            "global": np.array([int(r["is_global"]) == 1 for r in rows], dtype=bool),
        }
    return meta, series


def make_fig1(nodes: dict, edges_api: list[tuple[int, int]]) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 9.0), dpi=300)

    theta = np.linspace(0, 2 * np.pi, 300)
    for r in (0.33, 0.66, 1.0):
        ax.plot(r * np.cos(theta), r * np.sin(theta), color="#E2E8F0", lw=0.9, ls="--", zorder=0)

    for u, v in edges_api:
        nu, nv = nodes[u], nodes[v]
        if np.isnan(nu["pos_x"]) or np.isnan(nv["pos_x"]):
            continue
        col = FAC_COLORS.get(nu["faction"], "#64748B")
        ax.plot([nu["pos_x"], nv["pos_x"]], [nu["pos_y"], nv["pos_y"]], color=col, lw=1.6, alpha=0.60, zorder=2)

    for pid, nd in nodes.items():
        if np.isnan(nd["pos_x"]) or np.isnan(nd["pos_y"]):
            continue
        fac = nd["faction"]
        col = FAC_COLORS.get(fac, "#94A3B8")
        if pid == 0:
            ax.scatter(nd["pos_x"], nd["pos_y"], s=230, marker="h", facecolor="#0284C7", edgecolor="#0F172A", lw=1.5, zorder=6)
            ax.annotate(
                "Super Earth\n(Origin)", (nd["pos_x"], nd["pos_y"]),
                xytext=(0, -24), textcoords="offset points", ha="center", va="top",
                fontsize=10.5, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.90), zorder=7,
            )
            continue
        if nd["deg_api"] == 0:
            continue
        if nd["is_narrative"] == 1:
            sz = 78 + 40 * min(nd["mo_count"], 7)
            ax.scatter(nd["pos_x"], nd["pos_y"], s=sz, marker="*", facecolor=col, edgecolor="#0F172A", lw=0.8, zorder=5)
        else:
            ax.scatter(nd["pos_x"], nd["pos_y"], s=32, marker="o", facecolor=col, edgecolor="white", lw=0.5, alpha=0.80, zorder=3)

    box_specs = [
        ("Terminids", (0.72, 0.90), "Faction 1 Front\n(East)"),
        ("Automatons", (-0.99, 0.90), "Faction 2 Front\n(West / NW)"),
        ("Illuminate", (-0.99, -0.80), "Faction 3 Front\n(South)"),
    ]
    for fac, (bx, by), title in box_specs:
        ax.text(
            bx, by, title, ha="left", va="top", fontsize=11.5, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=FAC_COLORS[fac], lw=1.7, alpha=0.95), zorder=9,
        )

    legend_handles = [
        mlines.Line2D([], [], color="none", marker="*", markersize=13, markerfacecolor="#475569", markeredgecolor="#0F172A", label="Narrative-focused planet (Days 496–1037)"),
        mlines.Line2D([], [], color="none", marker="o", markersize=7.0, markerfacecolor="#475569", markeredgecolor="white", label="Non-narrative planet"),
        mlines.Line2D([], [], color="#475569", lw=1.8, label="Active supply link"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax.set_xlim(-1.06, 1.18)
    ax.set_ylim(-1.08, 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel("Galactic Coordinate X")
    ax.set_ylabel("Galactic Coordinate Y")
    ax.set_title("Latest Supply-Line Snapshot (N = 210, M = 336) & Narrative-Focused Nodes", pad=12)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_faction_subnetworks_map.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def mask_to_spans(days: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    in_span = False
    s0 = 0.0
    for i_d, val in enumerate(mask):
        if val and not in_span:
            s0 = days[i_d]
            in_span = True
        elif not val and in_span:
            spans.append((s0, days[i_d - 1]))
            in_span = False
    if in_span:
        spans.append((s0, days[-1]))
    return spans


def make_wtrc_timeseries(meta: dict, series: dict, out_name: str, k_thresh: int) -> None:
    start_day = meta["analysis_start_day"]
    end_day = meta["analysis_end_day"]

    fig, axes = plt.subplots(3, 1, figsize=(12.4, 8.8), dpi=300, sharex=True)

    for idx, fac in enumerate(FACTIONS):
        ax = axes[idx]
        col = FAC_COLORS[fac]
        lcol = FAC_LIGHT[fac]
        d_obj = series[(fac, k_thresh)]
        x_days = d_obj["days"]
        wtrc_t = d_obj["wtrc_t"]

        for gs, ge in mask_to_spans(x_days, d_obj["global"] & ~d_obj["own"]):
            ax.axvspan(gs, ge + 0.85, color="#94A3B8", alpha=0.30, zorder=0)
        for ms, me in mask_to_spans(x_days, d_obj["own"]):
            ax.axvspan(ms, me + 0.85, color=lcol, alpha=0.52, zorder=1)

        ax.axhline(1.0, color="#0F172A", lw=1.1, ls=":", zorder=2)
        ax.plot(x_days, wtrc_t, color=col, lw=1.55, zorder=4)

        pk_i = int(np.argmax(wtrc_t))
        pk_x = x_days[pk_i]
        pk_y = float(wtrc_t[pk_i])
        pk_sd = int(pk_x)
        ax.scatter([pk_x], [pk_y], s=68, marker="*", facecolor=col, edgecolor="#0F172A", lw=0.85, zorder=6)
        dx_pk = 14 if pk_x < 850 else -14
        ha_pk = "left" if dx_pk > 0 else "right"
        ax.annotate(
            f"Peak: {pk_y:.1f}× null\nDay {pk_sd}",
            (pk_x, pk_y), xytext=(dx_pk, -4), textcoords="offset points", ha=ha_pk, va="top",
            fontsize=9.8, fontweight="bold", color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=1.0, alpha=0.94),
            zorder=7,
        )

        handles = [
            mpatches.Patch(facecolor=lcol, alpha=0.65, edgecolor=col, lw=0.7, label="Own Narrative Event active"),
            mpatches.Patch(facecolor="#94A3B8", alpha=0.40, edgecolor="#64748B", lw=0.7, label="Global Narrative Event active"),
        ]
        ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8, ncol=2)

        ax.set_ylim(0, pk_y * 1.24)
        ax.set_ylabel("WTRC(t) / Null Mean", fontsize=11.4, fontweight="bold", color="#0F172A")
        ax.set_title(f"({chr(97 + idx)}) {FAC_LABELS[fac]} Subnetwork — Time-Varying WTRC(t) (k > {k_thresh}, Δ = 1 Day)", loc="left", pad=6, fontsize=12.4)
        ax.grid(axis="y", ls=":", alpha=0.45)

    axes[-1].set_xlim(start_day, end_day)
    axes[-1].set_xlabel("Galactic War Day (17 June 2025 – 10 December 2026; Days 496–1037)", fontsize=12.0)

    fig.suptitle(
        f"Time-Varying Weighted Temporal Rich Club WTRC(t) (k > {k_thresh}, Δ = 1 d) vs. Own & Global Narrative Events",
        fontsize=13.8, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.974], h_pad=1.35)
    fig.savefig(FIG_DIR / out_name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    nodes, edges_api = load_map_data()
    meta, series = load_wtrc_timeseries()
    print("Rendering Figure 1...")
    make_fig1(nodes, edges_api)
    print("Rendering Figure 2 (WTRC(t), k > 3, Delta = 1 d)...")
    make_wtrc_timeseries(meta, series, out_name="fig2_wtrc_timeseries_k3_delta1.png", k_thresh=3)
    print("Rendering Figure 3 (WTRC(t), k > 2, Delta = 1 d)...")
    make_wtrc_timeseries(meta, series, out_name="fig3_wtrc_timeseries_k2_delta1.png", k_thresh=2)
    print("All 3 report figures rendered cleanly!")


if __name__ == "__main__":
    main()
