from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "results" / "cross_faction"

SEED = 42
ANALYSIS_START_DAY = 496  # First day Illuminate gained active supply-line links (31 links)
N_BASE_NULLS = 100
FACTIONS = ["Terminids", "Automatons", "Illuminate"]
OWNER_CODE_TO_FACTION = {
    1: "Humans",
    2: "Terminids",
    3: "Automatons",
    4: "Illuminate",
}
EVENT_FAC_TO_FACTION = {
    "2": "Terminids",
    "3": "Automatons",
    "4": "Illuminate",
}

BAD_DISPATCH_PREFIX = re.compile(
    r"Dispatch:\s*(?:MAJOR ORDER (?:WON|FAILED|SUCCESS)|MINOR ORDER (?:WON|FAILED|SUCCESS)|WELL DONE|VICTORY|DEFEAT)",
    re.IGNORECASE,
)
GOOD_DISPATCH_BRIEF = re.compile(
    r"(NEW MAJOR ORDER|NEW MINOR ORDER|MAJOR ORDER|MINOR ORDER|STRATEGIC OPPORTUNITY|STRATEGIC GUIDANCE|NEW STRATEGIC DIRECTIVE|PHASE\s+[IVX]+:|ORDERED TO|OPERATION\s)",
    re.IGNORECASE,
)


def filter_super_earth(pids: list[int], txt: str) -> list[int]:
    """Remove boilerplate mentions such as 'Super Earth High Command'."""
    out: list[int] = []
    for pid in pids:
        if pid == 0:
            cleaned = re.sub(
                r"Super Earth(?:'s)?\s+(?:High Command|Armed Forces|citizens?|government|Ministry|"
                r"territory|federation|defense force|leadership|colonies|fleet|economy|sovereignty|"
                r"control|liberty|values|research|engineers|scientists|intelligence|infrastructure)",
                "",
                txt,
                flags=re.IGNORECASE,
            )
            cleaned = re.sub(
                r"(?:of|for|to|from)\s+Super Earth(?:'s)?\b(?!\s+itself)",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
            if not re.search(r"\bSuper Earth\b", cleaned, re.IGNORECASE):
                continue
        out.append(pid)
    return out


def infer_text_factions(txt: str) -> list[str]:
    """Infer participating faction(s) from order and briefing text."""
    low = txt.lower()
    hits = []
    if any(k in low for k in ["terminid", "gloom", "hive", "spores", "e-710", "e-711", "termicide", "tcs", "dragonroach", "biletitan", "charger", "bug"]):
        hits.append("Terminids")
    if any(k in low for k in ["automaton", "cyborg", "jet brigade", "incineration", "bot ", "bots", "cyberstan", "factory strider", "hulk", "trooper"]):
        hits.append("Automatons")
    if any(k in low for k in ["illuminate", "voteless", "fleshmob", "meridian", "squid", "overship", "leviathan", "harvester", "overseer"]):
        hits.append("Illuminate")
    return hits


def compute_basic_properties(G_in: nx.Graph, label: str, rng: np.random.Generator) -> dict:
    """Compute Table 1 basic properties plus ER and degree-preserving rewired clustering means."""
    G = G_in.subgraph([n for n, d in G_in.degree() if d > 0]).copy()
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n == 0:
        return {"label": label, "n_nodes": 0, "n_edges": 0}

    degs = [d for _, d in G.degree()]
    mean_k = float(np.mean(degs))
    max_k = int(max(degs))
    density = float(nx.density(G))
    clust = float(nx.average_clustering(G))
    assort = float(nx.degree_assortativity_coefficient(G)) if m > 1 else 0.0
    if math.isnan(assort):
        assort = 0.0

    er_c: list[float] = []
    rw_c: list[float] = []
    for _ in range(N_BASE_NULLS):
        g_er = nx.gnm_random_graph(n, m, seed=int(rng.integers(0, 10**9)))
        er_c.append(nx.average_clustering(g_er))

        g_rw = G.copy()
        if m >= 2:
            try:
                nx.double_edge_swap(
                    g_rw,
                    nswap=min(10 * m, 5000),
                    max_tries=min(100 * m, 50000),
                    seed=int(rng.integers(0, 10**9)),
                )
            except nx.NetworkXError:
                pass
        rw_c.append(nx.average_clustering(g_rw))

    return {
        "label": label,
        "n_nodes": n,
        "n_edges": m,
        "density": round(density, 5),
        "mean_k": round(mean_k, 3),
        "max_k": max_k,
        "clustering": round(clust, 4),
        "er_clustering_mean": round(float(np.mean(er_c)), 4),
        "rewired_clustering_mean": round(float(np.mean(rw_c)), 4),
        "assortativity": round(assort, 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print(f"Loading raw history and processed tables (window: Days {ANALYSIS_START_DAY}..end)...")
    with (RAW_DIR / "historydata.json").open("r", encoding="utf-8") as fh:
        hist = json.load(fh)
    events = hist["events"]
    max_day = max(int(ev["day"]) for ev in events)
    day_to_max_eind: dict[int, int] = {}
    day_to_date: dict[int, str] = {}
    for eind, ev in enumerate(events):
        d = int(ev["day"])
        day_to_max_eind[d] = eind
        if d not in day_to_date:
            day_to_date[d] = str(ev["time"])[:10]

    window_days_span = max_day - ANALYSIS_START_DAY + 1
    print(
        f"  Window: Day {ANALYSIS_START_DAY} ({day_to_date.get(ANALYSIS_START_DAY)}) "
        f"to Day {max_day} ({day_to_date.get(max_day)}) = {window_days_span} days"
    )

    nodes: dict[int, dict] = {}
    with (PROC_DIR / "nodes.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            nodes[int(row["planet_id"])] = row

    api_edges: list[tuple[int, int]] = []
    with (PROC_DIR / "static_edges.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["in_current_api"] == "True":
                api_edges.append((int(row["u"]), int(row["v"])))

    window_union_edges_set: set[tuple[int, int]] = set()
    window_edge_intervals: list[tuple[int, int, int, int, bool]] = []
    with (PROC_DIR / "temporal_edges.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            u, v = int(row["u"]), int(row["v"])
            sd = int(row["start_day"])
            ed = int(row["end_day"])
            act = row["is_active_at_end"] == "True"
            eff_ed = max_day if act else max(sd, ed - 1)
            if eff_ed >= ANALYSIS_START_DAY and sd <= max_day:
                window_union_edges_set.add((min(u, v), max(u, v)))
                window_edge_intervals.append((u, v, max(sd, ANALYSIS_START_DAY), min(eff_ed, max_day), act))

    # Parse planet state history (ownership, playability, daily player counts)
    print("Parsing temporal_planet_states.csv...")
    updates: dict[int, list[tuple[int, int, float | None, int | None]]] = defaultdict(list)
    enemy_owner_counts: dict[int, Counter] = defaultdict(Counter)
    with (PROC_DIR / "temporal_planet_states.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pid = int(row["planet_id"])
            eind = int(row["eind"])
            day = int(row["day"])
            pl_s = row["players"].strip()
            st_s = row["status_t"].strip()
            pl_v = (5.0 if pl_s == "<10" else float(pl_s)) if pl_s != "" else None
            st_v = int(st_s) if st_s != "" else None
            if st_v is not None:
                ow = OWNER_CODE_TO_FACTION.get(st_v >> 4)
                if ow in FACTIONS:
                    enemy_owner_counts[pid][ow] += 1
            updates[pid].append((eind, day, pl_v, st_v))

    enemy_event_counts: dict[int, Counter] = defaultdict(Counter)
    with (PROC_DIR / "temporal_events.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["event_type"] in ("campaign_start", "defense start", "invasion start", "defense lost", "invasion lost"):
                fac = EVENT_FAC_TO_FACTION.get(row["faction"])
                if fac in FACTIONS and row["planet_ids"]:
                    for ps in row["planet_ids"].split(";"):
                        if ps:
                            enemy_event_counts[int(ps)][fac] += 1

    # Partition planets deterministically into the three alien-faction subnetworks
    print("Assigning planets to faction subnetworks...")
    G_api = nx.Graph()
    G_api.add_nodes_from(nodes.keys())
    G_api.add_edges_from(api_edges)

    G_win_union = nx.Graph()
    G_win_union.add_nodes_from(nodes.keys())
    G_win_union.add_edges_from(sorted(window_union_edges_set))

    planet_faction: dict[int, str] = {}
    assignment_source: dict[int, str] = {}

    for comp in sorted(nx.connected_components(G_api), key=len, reverse=True):
        if len(comp) < 2:
            continue
        fac_votes = Counter()
        for pid in comp:
            cur_ow = nodes[pid].get("current_owner", "")
            if cur_ow == "Automaton":
                cur_ow = "Automatons"
            if cur_ow in FACTIONS:
                fac_votes[cur_ow] += 1
        assert len(fac_votes) == 1, f"Component mixes enemy owners: {fac_votes}"
        comp_fac = fac_votes.most_common(1)[0][0]
        for pid in comp:
            planet_faction[pid] = comp_fac
            assignment_source[pid] = "current_api_component"

    for pid in nodes:
        if pid in planet_faction:
            continue
        if pid == 0:
            planet_faction[pid] = "Core/SuperEarth"
            assignment_source[pid] = "galactic_center"
            continue
        combined = enemy_owner_counts[pid] + enemy_event_counts[pid]
        if combined:
            planet_faction[pid] = combined.most_common(1)[0][0]
            assignment_source[pid] = "historical_combat_owner"

    sector_votes: dict[str, Counter] = defaultdict(Counter)
    for pid, fac in planet_faction.items():
        if fac in FACTIONS:
            sector_votes[nodes[pid]["sector"]][fac] += 1
    for pid in nodes:
        if pid in planet_faction:
            continue
        sec = nodes[pid]["sector"]
        if sector_votes[sec]:
            planet_faction[pid] = sector_votes[sec].most_common(1)[0][0]
            assignment_source[pid] = "sector_majority"
        else:
            planet_faction[pid] = "Core/Unassigned"
            assignment_source[pid] = "unassigned_inner"

    cross_fac_win = sum(
        1 for u, v, _, _, _ in window_edge_intervals
        if planet_faction[u] in FACTIONS and planet_faction[v] in FACTIONS and planet_faction[u] != planet_faction[v]
    )
    same_fac_win = sum(
        1 for u, v, _, _, _ in window_edge_intervals
        if planet_faction[u] in FACTIONS and planet_faction[u] == planet_faction[v]
    )
    print(f"  Days {ANALYSIS_START_DAY}–{max_day} edge intervals: {same_fac_win} within-faction, {cross_fac_win} cross-faction.")

    # Extract Narrative Events (Major Orders, Minor Orders, Strategic Opportunities)
    print(f"Curating Narrative Events (start_day >= {ANALYSIS_START_DAY})...")
    dispatches_by_eind: dict[int, list[tuple[str, list[int]]]] = defaultdict(list)
    close_dispatches: list[tuple[int, int, str]] = []
    mo_outcomes: dict[str, tuple[str, int, int]] = {}
    raw_mo_starts: list[dict] = []
    mo_close_re = re.compile(r"^Major Order\s*\|\s*(A\d+-\d+-\d+[a-zA-Z]?)\b.*\bis\s+(won|lost|failed)\b", re.I)
    disp_close_re = re.compile(r"^\s*Dispatch:\s*MAJOR ORDER\s+(WON|LOST|FAILED)\b", re.I)

    for eind, ev in enumerate(events):
        day = int(ev["day"])
        for entry in ev.get("log", []):
            et = entry.get("type", "")
            txt = entry.get("text", "")
            pl_ids = [int(p[1]) for p in (entry.get("planet") or []) if isinstance(p, list) and len(p) >= 2]
            if et == "Dispatch":
                dispatches_by_eind[eind].append((txt, pl_ids))
                md = disp_close_re.search(txt)
                if md:
                    close_dispatches.append((eind, day, "Won" if md.group(1).upper() == "WON" else "Lost"))
            elif et in ("Major Order Won", "Major Order Lost"):
                m = re.search(r"\b(A\d+-\d+-\d+[a-zA-Z]?)\b", txt)
                if m:
                    mo_outcomes[m.group(1)] = ("Won" if et == "Major Order Won" else "Lost", eind, day)
            elif et == "Major Order Start":
                m = re.search(r"\b(A\d+-\d+-\d+[a-zA-Z]?)\b", txt)
                code = m.group(1) if m else f"UNK_{eind}"
                if txt.startswith("Minor Order"):
                    order_class = "Minor Order"
                elif "Strategic Opportunity" in txt:
                    order_class = "Strategic Opportunity"
                else:
                    order_class = "Major Order"
                m_obj = re.search(r"Objective:\s*(.+)$", txt)
                obj = m_obj.group(1).strip() if m_obj else ""
                raw_mo_starts.append({
                    "code": code,
                    "order_class": order_class,
                    "start_eind": eind,
                    "start_day": day,
                    "log_faction": str(entry.get("faction", "")),
                    "objective": obj,
                    "direct_pids": sorted(set(pl_ids)),
                    "text": txt,
                })
            else:
                # Recover mistagged structured close entries (e.g., type == "unknown")
                mc = mo_close_re.search(txt)
                if mc:
                    mo_outcomes[mc.group(1)] = ("Won" if mc.group(2).lower() == "won" else "Lost", eind, day)

    # Recover closing MAJOR ORDER WON/LOST/FAILED dispatches for primary MOs lacking a close tag
    primary_start_einds = sorted(r["start_eind"] for r in raw_mo_starts if r["order_class"] == "Major Order")
    recovered_closes = []
    for r in raw_mo_starts:
        code = r["code"]
        if r["order_class"] != "Major Order" or code in mo_outcomes:
            continue
        later = [e for e in primary_start_einds if e > r["start_eind"]]
        if not later:
            continue
        cands = [cd for cd in close_dispatches if r["start_eind"] < cd[0] < later[0]]
        if cands:
            c_eind, c_day, c_out = cands[-1]
            mo_outcomes[code] = (c_out, c_eind, c_day)
            recovered_closes.append({"code": code, "outcome": c_out, "start_day": r["start_day"], "end_day": c_day})
    if recovered_closes:
        print(f"  Recovered {len(recovered_closes)} closing dispatches: {recovered_closes}")

    curated_mos: list[dict] = []
    narrative_mo_count_t12: Counter = Counter()

    for r in raw_mo_starts:
        code = r["code"]
        outcome, end_eind, end_day = mo_outcomes.get(code, ("Active/Unresolved", len(events) - 1, max_day))
        dur_days = max(1, end_day - r["start_day"] + 1)

        pids = list(r["direct_pids"])
        tier = "T1_direct" if pids else "Unlinked"
        brief_text = ""

        if not pids:
            found: set[int] = set()
            for de in (r["start_eind"], r["start_eind"] + 1, r["start_eind"] + 2):
                for dtxt, dpids in dispatches_by_eind.get(de, []):
                    if not dpids or BAD_DISPATCH_PREFIX.search(dtxt):
                        continue
                    if GOOD_DISPATCH_BRIEF.search(dtxt):
                        cleaned = filter_super_earth(dpids, dtxt)
                        if cleaned:
                            found.update(cleaned)
                            if not brief_text:
                                brief_text = dtxt
            if found:
                pids = sorted(found)
                tier = "T2_dispatch"

        target_factions = [planet_faction[p] for p in pids if planet_faction.get(p) in FACTIONS]
        if target_factions:
            ev_facs = sorted(set(target_factions), key=lambda f: FACTIONS.index(f))
        elif r["log_faction"] in EVENT_FAC_TO_FACTION:
            ev_facs = [EVENT_FAC_TO_FACTION[r["log_faction"]]]
        else:
            all_txt = r["text"] + " " + brief_text
            if not brief_text:
                for de in (r["start_eind"], r["start_eind"] + 1, r["start_eind"] + 2):
                    for dtxt, _ in dispatches_by_eind.get(de, []):
                        if not BAD_DISPATCH_PREFIX.search(dtxt):
                            all_txt += " " + dtxt
            ev_facs = infer_text_factions(all_txt)

        if not ev_facs:
            ev_facs = list(FACTIONS)
            mo_fac = "All-Faction"
        elif len(ev_facs) == 1:
            mo_fac = ev_facs[0]
        elif len(ev_facs) == len(FACTIONS):
            mo_fac = "All-Faction"
        else:
            mo_fac = "Multi-Faction"

        in_window = r["start_day"] >= ANALYSIS_START_DAY
        curated_mos.append({
            "code": code,
            "order_class": r["order_class"],
            "in_analysis_window": in_window,
            "start_eind": r["start_eind"],
            "end_eind": end_eind,
            "start_day": r["start_day"],
            "end_day": end_day,
            "duration_days": dur_days,
            "outcome": outcome,
            "objective": r["objective"],
            "target_tier": tier,
            "mo_faction": mo_fac,
            "event_factions": ";".join(ev_facs),
            "n_targets": len(pids),
            "target_planet_ids": ";".join(str(p) for p in pids),
            "target_planet_names": ";".join(nodes[p]["name"] for p in pids),
            "text": r["text"],
        })

        if in_window:
            for p in pids:
                narrative_mo_count_t12[p] += 1

    with (PROC_DIR / "major_orders_curated.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(curated_mos[0].keys()))
        writer.writeheader()
        writer.writerows(curated_mos)

    # Build daily planet panel for Days 496–1037 (forward-filling from Day 1 to initialize Day 496)
    print(f"Building daily_planet_panel.csv (Days {ANALYSIS_START_DAY}..{max_day})...")
    day_mo_targets_t12: dict[int, set[int]] = defaultdict(set)
    for m in curated_mos:
        if not m["in_analysis_window"]:
            continue
        pids = [int(x) for x in m["target_planet_ids"].split(";") if x]
        for d in range(max(ANALYSIS_START_DAY, m["start_day"]), min(max_day, m["end_day"]) + 1):
            day_mo_targets_t12[d].update(pids)

    per_planet_series: dict[int, dict[int, tuple[float, int, int]]] = {}
    for pid in sorted(nodes.keys()):
        arr = sorted(updates.get(pid, []), key=lambda x: x[0])
        cur_pl = 0.0
        cur_st = 16
        idx = 0
        n_arr = len(arr)
        series = {}
        for d in range(1, max_day + 1):
            me = day_to_max_eind.get(d)
            if me is None:
                continue
            while idx < n_arr and arr[idx][0] <= me:
                _, _, pv, sv = arr[idx]
                if pv is not None:
                    cur_pl = pv
                if sv is not None:
                    cur_st = sv
                idx += 1
            if d >= ANALYSIS_START_DAY:
                playable = 1 if (cur_st & 0x0F) != 0 else 0
                owner_code = cur_st >> 4
                series[d] = (cur_pl, owner_code, playable)
        per_planet_series[pid] = series

    with (PROC_DIR / "daily_planet_panel.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["day", "planet_id", "faction_subnetwork", "players", "owner_code", "playable", "is_mo_target_t12"])
        for d in range(ANALYSIS_START_DAY, max_day + 1):
            if d not in day_to_max_eind:
                continue
            t12 = day_mo_targets_t12[d]
            for pid in sorted(nodes.keys()):
                pl_v, ow_c, play_v = per_planet_series[pid][d]
                if pl_v > 0 or play_v == 1 or pid in t12:
                    writer.writerow([d, pid, planet_faction[pid], pl_v, ow_c, play_v, 1 if pid in t12 else 0])

    # Write faction node metadata table
    with (PROC_DIR / "faction_nodes.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "planet_id", "name", "sector", "pos_x", "pos_y", "in_current_api",
            "faction_subnetwork", "assignment_source",
            "deg_current_api", "deg_window_union",
            "is_narrative_t12", "mo_count_t12",
        ])
        for pid in sorted(nodes.keys()):
            row = nodes[pid]
            writer.writerow([
                pid, row["name"], row["sector"], row["pos_x"], row["pos_y"], row["in_current_api"],
                planet_faction[pid], assignment_source[pid],
                G_api.degree(pid), G_win_union.degree(pid),
                1 if narrative_mo_count_t12[pid] > 0 else 0, narrative_mo_count_t12[pid],
            ])

    # Compute Table 1 basic properties on the latest API snapshot G_api only
    print("Computing Table 1 basic network properties (latest snapshot G_api)...")
    table1_rows = [compute_basic_properties(G_api, "Full Network", rng)]
    for fac in FACTIONS:
        fac_pids = [pid for pid, f in planet_faction.items() if f == fac]
        table1_rows.append(compute_basic_properties(G_api.subgraph(fac_pids).copy(), fac, rng))

    with (OUT_DIR / "table1_basic_properties.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table1_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table1_rows)

    window_events = [m for m in curated_mos if m["in_analysis_window"]]
    summary = {
        "analysis_window": {
            "start_day": ANALYSIS_START_DAY,
            "start_date_utc": day_to_date.get(ANALYSIS_START_DAY),
            "end_day": max_day,
            "end_date_utc": day_to_date.get(max_day),
            "n_days": window_days_span,
        },
        "n_total_catalog_nodes": len(nodes),
        "n_connected_api_nodes": sum(1 for _, d in G_api.degree() if d > 0),
        "n_connected_window_nodes": sum(1 for _, d in G_win_union.degree() if d > 0),
        "n_window_union_edges": G_win_union.number_of_edges(),
        "faction_node_counts_all": dict(Counter(planet_faction.values())),
        "assignment_source_counts": dict(Counter(assignment_source.values())),
        "window_edge_intervals_within_faction": same_fac_win,
        "window_edge_intervals_cross_faction": cross_fac_win,
        "window_events_total": len(window_events),
        "window_faction_event_assignments_total": sum(len(m["event_factions"].split(";")) for m in window_events),
        "window_events_by_class": dict(Counter(m["order_class"] for m in window_events)),
        "window_events_by_tier": dict(Counter(m["target_tier"] for m in window_events)),
        "window_events_by_faction": dict(Counter(m["mo_faction"] for m in window_events)),
        "window_events_inclusive_by_faction": {
            f: sum(1 for m in window_events if f in m["event_factions"].split(";")) for f in FACTIONS
        },
        "unique_narrative_nodes_t12_by_faction": {
            f: sum(1 for p in narrative_mo_count_t12 if planet_faction[p] == f)
            for f in FACTIONS + ["Core/SuperEarth", "Core/Unassigned"]
        },
        "recovered_dispatch_closes": recovered_closes,
        "table1": table1_rows,
    }
    with (OUT_DIR / "dataset_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== Dataset Preparation Complete ===")
    print(f"Window Narrative Events: {summary['window_events_total']} | Faction assignments: {summary['window_faction_event_assignments_total']}")
    print("By class:", summary["window_events_by_class"])
    print("By tier:", summary["window_events_by_tier"])
    print("By faction:", summary["window_events_by_faction"])
    print("Table 1 (G_api):")
    for r in table1_rows:
        print(
            f"  {r['label']:14s} | N={r['n_nodes']:3d} M={r['n_edges']:3d} "
            f"dens={r['density']:.4f} <k>={r['mean_k']:.2f} k_max={r['max_k']} "
            f"C={r['clustering']:.3f} (ER={r['er_clustering_mean']:.3f}, Rew={r['rewired_clustering_mean']:.3f}) "
            f"r={r['assortativity']:+.3f}"
        )


if __name__ == "__main__":
    main()
