# nba-honors-forecaster (1977–present)

## What it is
Predict NBA honors selections (All-Star, All-NBA) from regular-season stats.

See `src/README_DATA.md` for a high-level data dictionary.

**Tasks**
- **All-Star classifier** (binary label: `is_allstar`)
- **All-NBA classifier** (binary label: `is_allnba`)

## Repo structure
- `src/` — dataset build + training + prediction CLI
- `data/` — input CSVs (provided) + derived outputs (notebooks use derived)
- `notebooks/` — one notebook demonstrating training + evaluation
- `reports/` — short markdown report (e.g., 2024)
- `examples/` — sample CLI output

## How to run (≤ 3 commands)
> Assumes you’ve placed the provided CSVs into `data/raw/`.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m src.build_dataset
python -m src.train && python -m src.predict --season 2024 --task allstar
```

## High-level approach
1. Build a season-level player dataset from provided CSVs:
   - player season totals (`roster_stats_data.csv`)
   - team context (`team_ratings_data.csv`)
   - labels: All-Star (`allstar_roster_data.csv`), All-NBA (`allnba_data.csv`)
2. Normalize player names across files using a simple helper (unidecode + punctuation stripping).
3. Train baseline models with **time-based splits** (train on earlier seasons, validate on later seasons).
4. Predict top candidates for a given season + task.

## Example output
A committed sample (2024):
- `examples/sample_output_allstar_2024.csv`
- `examples/sample_output_allnba_2024.csv`

Snippet:
```text
Year,player_name,prob,is_allstar
2024,Giannis Antetokounmpo,0.9992,1
2024,Luka Dončić,0.9987,0
2024,Nikola Jokić,0.9986,0
...
```

## Notes / constraints
- No live scraping at runtime.
- Name matching is best-effort; match rate is logged.

