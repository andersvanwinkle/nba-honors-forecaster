# Data dictionary (high-level)

This project builds a season-level player dataset from provided CSVs.

## Inputs (expected in `data/raw/`)
- `roster_stats_data.csv`
  - Player season totals keyed by `Year` (season end-year) + `Team` + `PLAYER`.
  - Most stat columns may be stored as strings in the CSV; the build step coerces them to numeric.
  - Rows where `PLAYER == "Team Totals"` are dropped.

- `team_ratings_data.csv`
  - Team context stats keyed by `Year` + `Team` (e.g., ORTG/DRTG/NRTG, W/L%, etc.).
  - These are prefixed with `team_` when merged into the player table.

- `allstar_roster_data.csv`
  - Labels for All-Star selection keyed by `Year` + `Player`.

- `allnba_data.csv`
  - Labels for All-NBA selection.
  - Uses `Season` strings like `2023-24`, which are converted to end-year `2024`.
  - Players are listed across columns (often unnamed). The build step melts this into long form.

## Output (written to `data/processed/`)
- `player_seasons_1977_present.csv`
  - one row per player-season-team (as provided in `roster_stats_data.csv`)
  - features: numeric player totals + `team_...` context features
  - labels:
    - `is_allstar` (0/1)
    - `is_allnba` (0/1)
    - `allnba_team` ("1st"/"2nd"/"3rd" for inspection when available)

