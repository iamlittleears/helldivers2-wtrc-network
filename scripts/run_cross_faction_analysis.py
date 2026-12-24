from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "results" / "cross_faction"

SEED = 42
ANALYSIS_START_DAY = 496  # First day Illuminate gained active supply-line links
N_NULLS = 200
FACTIONS = ["Terminids", "Automatons", "Illuminate"]
K_THRESHOLDS = [3, 2]  # Ordered to match report table & figures (k > 3, then k > 2)


def build_faction_temporal_arrays(
    fac_intervals: list[tuple[int, int, int, int]],
    daily_players: dict[int, dict[int, float]],
    start_day: int,
    n_days: int,
) -> dict:
    """Build daily edge-activity and geometric-mean co-allocation weight matrices."""
    edge_active: dict[tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros(n_days, dtype=bool))
    for u, v, sd, ed in fac_intervals:
        s_idx = max(0, sd - start_day)
        e_idx = min(n_days - 1, ed - start_day)
        if e_idx >= s_idx:
            edge_active[(u, v)][s_idx : e_idx + 1] = True

    edges = sorted(edge_active.keys())
    E = len(edges)
    active_mat = np.zeros((n_days, E), dtype=bool)
    weight_geom = np.zeros((n_days, E), dtype=np.float64)

    active_nodes = sorted({u for u, v in edges} | {v for u, v in edges})
    node_to_idx = {u: i for i, u in enumerate(active_nodes)}
    N = len(active_nodes)

    player_mat = np.zeros((n_days, N), dtype=np.float64)
    for d_idx in range(n_days):
        pls = daily_players.get(start_day + d_idx, {})
        for i, pid in enumerate(active_nodes):
            player_mat[d_idx, i] = pls.get(pid, 0.0)

    edge_u = np.array([node_to_idx[u] for u, v in edges], dtype=np.int32)
    edge_v = np.array([node_to_idx[v] for u, v in edges], dtype=np.int32)
    agg_deg = np.zeros(N, dtype=np.int32)

    for e_idx, (u, v) in enumerate(edges):
        act = edge_active[(u, v)]
        active_mat[:, e_idx] = act
        iu, iv = node_to_idx[u], node_to_idx[v]
        weight_geom[:, e_idx] = np.where(act, np.sqrt(player_mat[:, iu] * player_mat[:, iv]), 0.0)
        agg_deg[iu] += 1
        agg_deg[iv] += 1

    day_active_e = [np.flatnonzero(active_mat[t]) for t in range(n_days)]
    return {
        "active_nodes": active_nodes,
        "edges": edges,
        "edge_u": edge_u,
        "edge_v": edge_v,
        "weight_geom": weight_geom,
        "agg_deg": agg_deg,
        "day_active_e": day_active_e,
        "n_days": n_days,
        "start_day": start_day,
    }


def compute_daily_wtrc_nulls(
    data: dict,
    rich_edge_masks: dict[int, np.ndarray],
    n_nulls: int,
    rng: np.random.Generator,
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Compute observed daily rich-club weights W_{>k}(t) and the grand mean null
    weight <W_{>k}^null> over T days and B within-day weight-permuted networks.
    """
    T = data["n_days"]
    wmat = data["weight_geom"]
    day_active_e = data["day_active_e"]

    obs_W = {k: wmat[:, mask].sum(axis=1) for k, mask in rich_edge_masks.items()}
    null_W = {k: np.zeros((n_nulls, T), dtype=np.float64) for k in rich_edge_masks}

    day_weights = [wmat[t, day_active_e[t]] for t in range(T)]
    day_rich_local = {
        k: [mask[day_active_e[t]] for t in range(T)] for k, mask in rich_edge_masks.items()
    }

    for b in range(n_nulls):
        for t in range(T):
            w_act = day_weights[t]
            if len(w_act) == 0:
                continue
            w_perm = w_act[rng.permutation(len(w_act))]
            for k in rich_edge_masks:
                m_loc = day_rich_local[k][t]
                if m_loc.any():
                    null_W[k][b, t] = w_perm[m_loc].sum()

    null_grand_mean = {k: float(null_W[k].mean()) for k in rich_edge_masks}
    return obs_W, null_grand_mean


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    nodes_meta: dict[int, dict] = {}
    with (PROC_DIR / "faction_nodes.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pid = int(row["planet_id"])
            nodes_meta[pid] = {
                "planet_id": pid,
                "name": row["name"],
                "faction": row["faction_subnetwork"],
            }

    edge_intervals: list[tuple[int, int, int, int, bool]] = []
    max_day = 0
    with (PROC_DIR / "temporal_edges.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sd = int(row["start_day"])
            ed = int(row["end_day"])
            max_day = max(max_day, ed)
            edge_intervals.append((int(row["u"]), int(row["v"]), sd, ed, row["is_active_at_end"] == "True"))

    n_days = max_day - ANALYSIS_START_DAY + 1
    fac_intervals_map: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for u, v, sd, ed, act in edge_intervals:
        fu, fv = nodes_meta[u]["faction"], nodes_meta[v]["faction"]
        eff_ed = max_day if act else max(sd, ed - 1)
        if eff_ed >= ANALYSIS_START_DAY and sd <= max_day and fu == fv and fu in FACTIONS:
            fac_intervals_map[fu].append((min(u, v), max(u, v), max(sd, ANALYSIS_START_DAY), min(eff_ed, max_day)))

    all_events: list[dict] = []
    with (PROC_DIR / "major_orders_curated.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["in_analysis_window"] == "True":
                all_events.append({
                    "code": row["code"],
                    "start_day": max(ANALYSIS_START_DAY, int(row["start_day"])),
                    "end_day": min(max_day, int(row["end_day"])),
                    "mo_faction": row["mo_faction"],
                    "event_factions": [f for f in row["event_factions"].split(";") if f in FACTIONS],
                })

    daily_players: dict[int, dict[int, float]] = defaultdict(dict)
    with (PROC_DIR / "daily_planet_panel.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            d = int(row["day"])
            if d < ANALYSIS_START_DAY:
                continue
            pl = float(row["players"])
            if pl > 0:
                daily_players[d][int(row["planet_id"])] = pl

    # Event-day indicator masks (inclusive multi-faction & global event assignment)
    own_event_days = {f: np.zeros(n_days, dtype=bool) for f in FACTIONS}
    own_non_global_days = {f: np.zeros(n_days, dtype=bool) for f in FACTIONS}
    global_event_days = {f: np.zeros(n_days, dtype=bool) for f in FACTIONS}
    other_event_days = {f: np.zeros(n_days, dtype=bool) for f in FACTIONS}

    for m in all_events:
        ev_facs = set(m["event_factions"])
        s_i = m["start_day"] - ANALYSIS_START_DAY
        e_i = m["end_day"] - ANALYSIS_START_DAY + 1
        for f in FACTIONS:
            if f in ev_facs:
                own_event_days[f][s_i:e_i] = True
                if m["mo_faction"] == "All-Faction":
                    global_event_days[f][s_i:e_i] = True
                else:
                    own_non_global_days[f][s_i:e_i] = True
            else:
                other_event_days[f][s_i:e_i] = True

    total_assignments = sum(len(m["event_factions"]) for m in all_events)
    summary_rows: list[dict] = []
    ts_rows: list[dict] = []
    results_json: dict = {
        "metadata": {
            "seed": SEED,
            "analysis_start_day": ANALYSIS_START_DAY,
            "analysis_end_day": max_day,
            "n_days": n_days,
            "delta_days": 1,
            "k_thresholds": K_THRESHOLDS,
            "n_nulls": N_NULLS,
            "n_unique_events": len(all_events),
            "n_faction_event_assignments": total_assignments,
        },
        "factions": {},
    }

    print(f"Running daily WTRC(t) (Delta = 1 d, k > 3 and k > 2, B = {N_NULLS}) for Days {ANALYSIS_START_DAY}–{max_day}...")
    for fac in FACTIONS:
        data = build_faction_temporal_arrays(fac_intervals_map[fac], daily_players, ANALYSIS_START_DAY, n_days)
        agg_deg = data["agg_deg"]
        eu, ev = data["edge_u"], data["edge_v"]

        rich_edge_masks: dict[int, np.ndarray] = {}
        rich_meta: dict[str, dict] = {}
        for k in K_THRESHOLDS:
            rn = agg_deg > k
            em = rn[eu] & rn[ev]
            rich_edge_masks[k] = em
            rich_meta[f"k>{k}"] = {
                "n_rich_nodes": int(rn.sum()),
                "n_rich_edges": int(em.sum()),
            }

        obs_W, null_mean = compute_daily_wtrc_nulls(data, rich_edge_masks, N_NULLS, rng)

        n_fac_events = sum(1 for m in all_events if fac in m["event_factions"])
        pct_events = round(100.0 * n_fac_events / total_assignments, 1)
        mask_own = own_event_days[fac]
        mask_oth = (~mask_own) & other_event_days[fac]

        results_json["factions"][fac] = {
            "n_narrative_events": n_fac_events,
            "pct_total_narrative_events": pct_events,
            "n_own_event_days": int(mask_own.sum()),
            "n_other_event_days": int(mask_oth.sum()),
            "thresholds": {},
        }

        for k in K_THRESHOLDS:
            wtrc_t = obs_W[k] / null_mean[k]
            own_mean = float(wtrc_t[mask_own].mean())
            oth_mean = float(wtrc_t[mask_oth].mean())
            pk_idx = int(np.argmax(wtrc_t))
            pk_val = float(wtrc_t[pk_idx])
            pk_day = ANALYSIS_START_DAY + pk_idx

            results_json["factions"][fac]["thresholds"][f"k>{k}"] = {
                **rich_meta[f"k>{k}"],
                "null_grand_mean": round(null_mean[k], 2),
                "own_event_mean": round(own_mean, 4),
                "other_event_mean": round(oth_mean, 4),
                "peak_wtrc": round(pk_val, 2),
                "peak_day": pk_day,
            }

            summary_rows.append({
                "threshold": f"k>{k}",
                "faction": fac,
                "pct_total_narrative_events": pct_events,
                "own_event_mean": round(own_mean, 2),
                "other_event_mean": round(oth_mean, 2),
                "peak_wtrc": round(pk_val, 1),
                "peak_day": pk_day,
            })

            for t in range(n_days):
                ts_rows.append({
                    "day": ANALYSIS_START_DAY + t,
                    "faction": fac,
                    "threshold": f"k>{k}",
                    "obs_weight": round(float(obs_W[k][t]), 2),
                    "null_grand_mean": round(null_mean[k], 2),
                    "wtrc_t": round(float(wtrc_t[t]), 6),
                    "is_own_non_global": int(own_non_global_days[fac][t]),
                    "is_global": int(global_event_days[fac][t]),
                })

            print(
                f"  k>{k} | {fac:10s} | Events={pct_events:4.1f}% ({n_fac_events}) "
                f"| Own={own_mean:.2f} | Other={oth_mean:.2f} | Peak={pk_val:.1f}x (Day {pk_day}) "
                f"| null_mean={null_mean[k]:.2f}"
            )

    summary_rows.sort(key=lambda r: (0 if r["threshold"] == "k>3" else 1, FACTIONS.index(r["faction"])))
    with (OUT_DIR / "wtrc_daily_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with (OUT_DIR / "wtrc_daily_timeseries.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ts_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ts_rows)

    with (OUT_DIR / "wtrc_results.json").open("w", encoding="utf-8") as fh:
        json.dump(results_json, fh, indent=2)

    print("Daily WTRC(t) analysis complete!")


if __name__ == "__main__":
    main()
