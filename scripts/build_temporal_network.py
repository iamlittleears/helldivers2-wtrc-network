from __future__ import annotations

import csv
import json
import zlib
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_DIR = REPO_ROOT / "data" / "processed"


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def read_zlib_json(path: Path):
    return json.loads(zlib.decompress(path.read_bytes()).decode("utf-8"))


def clean_str(val) -> str:
    if val is None:
        return ""
    return str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw JSON files...")
    hist = read_json(RAW_DIR / "historydata.json")
    resort = read_json(RAW_DIR / "resort.json")
    gstates = read_zlib_json(RAW_DIR / "gstates.json")
    planets_api = read_json(RAW_DIR / "planets_api_v1.json")

    events = hist["events"]
    last_eind = len(events) - 1
    gal_static = hist["galaxystatic"]
    links_lookup = gstates["links"]

    # Index API planets and collect current API undirected edges
    api_by_id: dict[int, dict] = {}
    api_edges: set[tuple[int, int]] = set()
    for p in planets_api:
        pid = int(p["index"])
        api_by_id[pid] = p
        for w in p.get("waypoints") or []:
            v = int(w)
            if pid != v:
                api_edges.add((min(pid, v), max(pid, v)))

    planet_names = {int(k): str(v["name"]) for k, v in gal_static.items()}
    all_planet_ids = sorted(int(k) for k in gal_static.keys())

    # ------------------------------------------------------------------
    # 1. nodes.csv
    # ------------------------------------------------------------------
    print("Writing nodes.csv...")
    with (OUT_DIR / "nodes.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "planet_id",
                "name",
                "sector",
                "biome",
                "pos_x",
                "pos_y",
                "in_current_api",
                "initial_owner",
                "current_owner",
                "max_health",
                "missions_won",
                "missions_lost",
                "deaths",
                "terminid_kills",
                "automaton_kills",
                "illuminate_kills",
            ]
        )
        for pid in all_planet_ids:
            gs = gal_static[str(pid)]
            biome = ""
            px = ""
            py = ""
            for rec in resort.get(str(pid), []):
                if rec.get("biome") is not None:
                    biome = str(rec["biome"])
                pos = rec.get("position")
                if pos is not None:
                    px = str(pos["x"])
                    py = str(pos["y"])

            ap = api_by_id.get(pid)
            in_api = ap is not None
            st = (ap.get("statistics") or {}) if ap else {}
            writer.writerow(
                [
                    pid,
                    clean_str(gs["name"]),
                    clean_str(gs["sector"]),
                    clean_str(biome),
                    px,
                    py,
                    in_api,
                    clean_str(ap.get("initialOwner")) if ap else "",
                    clean_str(ap.get("currentOwner")) if ap else "",
                    clean_str(ap.get("maxHealth")) if ap else "",
                    clean_str(st.get("missionsWon")) if ap else "",
                    clean_str(st.get("missionsLost")) if ap else "",
                    clean_str(st.get("deaths")) if ap else "",
                    clean_str(st.get("terminidKills")) if ap else "",
                    clean_str(st.get("automatonKills")) if ap else "",
                    clean_str(st.get("illuminateKills")) if ap else "",
                ]
            )

    # ------------------------------------------------------------------
    # 2. temporal_events.csv
    # ------------------------------------------------------------------
    print("Writing temporal_events.csv...")
    ev_row_count = 0
    with (OUT_DIR / "temporal_events.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "eind",
                "timestamp",
                "time_utc",
                "day",
                "mo",
                "event_type",
                "faction",
                "planet_ids",
                "planet_names",
                "text",
            ]
        )
        for eind, ev in enumerate(events):
            ts = ev["timestamp"]
            tu = ev["time"]
            day = ev["day"]
            mo = clean_str(ev.get("mo"))
            for entry in ev.get("log", []):
                p_ids = []
                p_names = []
                for pair in entry.get("planet") or []:
                    if isinstance(pair, list) and len(pair) >= 2:
                        p_names.append(str(pair[0]))
                        p_ids.append(str(pair[1]))
                writer.writerow(
                    [
                        eind,
                        ts,
                        tu,
                        day,
                        mo,
                        clean_str(entry.get("type")),
                        clean_str(entry.get("faction")),
                        ";".join(p_ids),
                        ";".join(p_names),
                        clean_str(entry.get("text")),
                    ]
                )
                ev_row_count += 1

    # ------------------------------------------------------------------
    # 3. temporal_planet_states.csv + index link2 transitions per eind
    # ------------------------------------------------------------------
    print("Writing temporal_planet_states.csv and indexing link transitions...")
    link_updates_by_eind: dict[int, list[tuple[int, str]]] = defaultdict(list)
    state_row_count = 0
    with (OUT_DIR / "temporal_planet_states.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "planet_id",
                "eind",
                "timestamp",
                "time_utc",
                "day",
                "players",
                "hp",
                "regen",
                "status_t",
                "dss",
                "adiv",
                "link_set_id",
                "hidden",
            ]
        )
        for p_key in sorted(resort.keys(), key=int):
            pid = int(p_key)
            for rec in resort[p_key]:
                eind = int(rec["eind"])
                ev = events[eind]
                l2 = rec.get("link2")
                l2_str = ""
                if l2 is not None:
                    l2_str = str(l2)
                    link_updates_by_eind[eind].append((pid, l2_str))

                writer.writerow(
                    [
                        pid,
                        eind,
                        ev["timestamp"],
                        ev["time"],
                        ev["day"],
                        clean_str(rec.get("pl")),
                        clean_str(rec.get("hp")),
                        clean_str(rec.get("r")),
                        clean_str(rec.get("t")),
                        clean_str(rec.get("dss")),
                        clean_str(rec.get("adiv")),
                        l2_str,
                        clean_str(rec.get("hidden")),
                    ]
                )
                state_row_count += 1

    # ------------------------------------------------------------------
    # 4. Reconstruct temporal_edges.csv & static_edges.csv
    # ------------------------------------------------------------------
    print("Reconstructing temporal supply-line intervals...")
    cur_adj: dict[int, set[int]] = {}
    active_edges: dict[tuple[int, int], int] = {}
    intervals: list[tuple[int, int, int, int, bool]] = []

    for eind in sorted(link_updates_by_eind.keys()):
        touched_pairs: set[tuple[int, int]] = set()
        for u, l2_str in link_updates_by_eind[eind]:
            for old_v in cur_adj.get(u, ()):
                touched_pairs.add((min(u, old_v), max(u, old_v)))

            new_set: set[int] = set()
            for nv in links_lookup.get(l2_str, ()):
                v = int(nv)
                if v != u:
                    new_set.add(v)
                    touched_pairs.add((min(u, v), max(u, v)))
            cur_adj[u] = new_set

        for pair in touched_pairs:
            a, b = pair
            is_now_active = (b in cur_adj.get(a, ())) or (a in cur_adj.get(b, ()))
            was_active = pair in active_edges
            if is_now_active and not was_active:
                active_edges[pair] = eind
            elif not is_now_active and was_active:
                start_eind = active_edges.pop(pair)
                intervals.append((a, b, start_eind, eind, False))

    for (a, b), start_eind in active_edges.items():
        intervals.append((a, b, start_eind, last_eind, True))

    intervals.sort(key=lambda x: (x[2], x[0], x[1]))

    print("Writing temporal_edges.csv...")
    edge_agg: dict[tuple[int, int], dict] = {}
    with (OUT_DIR / "temporal_edges.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "u",
                "v",
                "u_name",
                "v_name",
                "start_eind",
                "start_timestamp",
                "start_time_utc",
                "start_day",
                "end_eind",
                "end_timestamp",
                "end_time_utc",
                "end_day",
                "is_active_at_end",
            ]
        )
        for u, v, se, ee, act in intervals:
            s_ev = events[se]
            e_ev = events[ee]
            writer.writerow(
                [
                    u,
                    v,
                    clean_str(planet_names.get(u, "")),
                    clean_str(planet_names.get(v, "")),
                    se,
                    s_ev["timestamp"],
                    s_ev["time"],
                    s_ev["day"],
                    ee,
                    e_ev["timestamp"],
                    e_ev["time"],
                    e_ev["day"],
                    act,
                ]
            )
            pair = (u, v)
            s_day = int(s_ev["day"])
            e_day = int(e_ev["day"])
            if pair not in edge_agg:
                edge_agg[pair] = {
                    "first_day": s_day,
                    "last_day": e_day,
                    "active_at_end": act,
                    "n_intervals": 1,
                }
            else:
                agg = edge_agg[pair]
                agg["first_day"] = min(agg["first_day"], s_day)
                agg["last_day"] = max(agg["last_day"], e_day)
                if act:
                    agg["active_at_end"] = True
                agg["n_intervals"] += 1

    for pair in api_edges:
        if pair not in edge_agg:
            edge_agg[pair] = {
                "first_day": "",
                "last_day": "",
                "active_at_end": True,
                "n_intervals": 0,
            }

    print("Writing static_edges.csv...")
    sorted_static = sorted(edge_agg.keys())
    with (OUT_DIR / "static_edges.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "u",
                "v",
                "u_name",
                "v_name",
                "in_current_api",
                "active_at_history_end",
                "first_seen_day",
                "last_seen_day",
                "active_intervals_count",
            ]
        )
        for u, v in sorted_static:
            agg = edge_agg[(u, v)]
            writer.writerow(
                [
                    u,
                    v,
                    clean_str(planet_names.get(u, "")),
                    clean_str(planet_names.get(v, "")),
                    (u, v) in api_edges,
                    agg["active_at_end"],
                    agg["first_day"],
                    agg["last_day"],
                    agg["n_intervals"],
                ]
            )

    print("\n=== Build Complete ===")
    print(f"nodes.csv                  : {len(all_planet_ids)} rows")
    print(f"static_edges.csv           : {len(sorted_static)} unique undirected edges")
    print(f"temporal_edges.csv         : {len(intervals)} edge intervals ({len(active_edges)} active at end)")
    print(f"temporal_events.csv        : {ev_row_count} rows")
    print(f"temporal_planet_states.csv : {state_row_count} rows")


if __name__ == "__main__":
    main()
