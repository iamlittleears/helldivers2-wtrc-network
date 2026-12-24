# Helldivers 2 Galactic War — Weighted Temporal Rich-Club (WTRC) Analysis

Code, archived network data, and reproducible analysis outputs for **COMP0123 (Complex Networks and Online Social Networks)**.

## Overview

This repository constructs a daily weighted temporal network of planets linked by undirected supply lines in *Helldivers 2* over the equal active-supply-line three-faction window (**Days 496–1037**; 17 June 2025 – 10 December 2026; 542 daily snapshots) and evaluates:

1. **Latest-snapshot basic network properties** (`G_api`: $N=210, M=336$) across the full network and the three topologically disconnected alien-faction subnetworks (`Faction 1`: Terminids, `Faction 2`: Automatons, `Faction 3`: Illuminate), benchmarked against $B=100$ Erdős–Rényi $G(n,m)$ and $B=100$ degree-preserving double-edge-swap rewired null graphs.
2. **Daily time-varying Weighted Temporal Rich Club $\mathrm{WTRC}_{>k}(t)$** (Kruse et al., 2025) at degree thresholds $k > 3$ and $k > 2$ ($\Delta = 1$ day), using geometric-mean player co-allocation link weights $w_{uv}(t) = \sqrt{p_u(t) p_v(t)}$ normalized against $B = 200$ within-day weight-permuted null networks (`seed = 42`).

## Repository Structure

```text
scripts/
  download_data.py              # Downloads the 4 raw JSON files & writes SHA-256 manifest
  build_temporal_network.py     # Parses raw JSON archives into clean CSV tables
  prepare_faction_dataset.py    # Partitions factions, curates Narrative Events, computes Table 1
  run_cross_faction_analysis.py # Computes daily WTRC(t) (k > 3 and k > 2, B = 200 nulls) & Table 2
  plot_final_figures.py         # Renders Figures 1–3 at 300 DPI
data/
  raw/                          # Archived raw JSON snapshot (16 December 2026) & SHA-256 manifest
  processed/                    # Parsed node, edge, event, and daily panel CSV tables
results/
  cross_faction/                # Reproducible summary tables, JSON outputs, and Figures 1–3
```

## Reproducing All Tables and Figures

Install Python 3 dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline using the archived raw snapshot in `data/raw/` (omit `download_data.py` to preserve the exact 16 December 2026 snapshot):

```bash
python scripts/build_temporal_network.py
python scripts/prepare_faction_dataset.py
python scripts/run_cross_faction_analysis.py
python scripts/plot_final_figures.py
```

## Data Sources

- **Helldivers 2 Community API v1 (Planets Endpoint):** `https://api.helldivers2.dev/api/v1/planets` (accessed 16 December 2026)
- **CrosswaveOmega Historical Galactic War Archive:** `https://raw.githubusercontent.com/CrosswaveOmega/helldiversplanettable/master/src/data/` (`historydata.json`, `gstates.json`, `resort.json`; accessed 16 December 2026)
