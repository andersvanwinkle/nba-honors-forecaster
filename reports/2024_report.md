# 2024 season report (end-year 2024)

This is a deliberately scoped baseline report for **honors prediction from regular-season totals**.

## Data + labels
Inputs (provided CSVs under `data/raw/`):
- `roster_stats_data.csv` — player season totals by `Year` + `Team`
- `team_ratings_data.csv` — team context features by `Year` + `Team`
- `allstar_roster_data.csv` — All-Star selections by `Year` + `Player`
- `allnba_data.csv` — All-NBA teams by season (e.g. `2023-24`) with players listed in columns

### Name normalization / matching
We match labels to stats using:
- `Year` (season end-year)
- `normalize_name(player)` = unidecode → lowercase → strip punctuation/extra spaces → drop trailing position tokens (C/F/G/PG/SG/SF/PF)

Match rates from `python -m src.build_dataset`:
- **All-Star match**: 569/608 = **93.6%**
- **All-NBA match**: 660/660 = **100.0%**

## Baseline modeling
Two baselines per task:
- Logistic regression (`logreg`)
- Random forest (`rf`)

Training uses a **time-based split**:
- Train: 1977–2023
- Test: 2024

Metrics (AUC) are written to `reports/training_summary.md`.

## Example predictions (2024)
See:
- `examples/sample_output_allstar_2024.csv`
- `examples/sample_output_allnba_2024.csv`

Notes:
- These are *probability rankings*; there is no explicit constraint on roster size / positions / conference.
- This baseline intentionally does not model injuries, games missed, or mid-season trades beyond what’s in the provided totals.
