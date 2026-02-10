from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"

ROSTER_STATS_CSV = RAW_DIR / "roster_stats_data.csv"
TEAM_RATINGS_CSV = RAW_DIR / "team_ratings_data.csv"
ALLSTAR_CSV = RAW_DIR / "allstar_roster_data.csv"
ALLNBA_CSV = RAW_DIR / "allnba_data.csv"

DATASET_OUT = PROCESSED_DIR / "player_seasons_1977_present.parquet"
TRAIN_REPORT_OUT = ROOT / "reports" / "training_summary.md"
