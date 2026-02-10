from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd
import joblib

from .config import DATASET_OUT, MODELS_DIR


def _load_dataset() -> pd.DataFrame:
    if DATASET_OUT.exists():
        try:
            return pd.read_parquet(DATASET_OUT)
        except Exception:
            pass
    csv_fallback = DATASET_OUT.with_suffix(".csv")
    if csv_fallback.exists():
        return pd.read_csv(csv_fallback)
    raise FileNotFoundError("Dataset not found; run python -m src.build_dataset")


def _load_model(task: str, model_name: str, test_year: int) -> dict:
    path = MODELS_DIR / f"{task}_{model_name}_testyear{test_year}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Run python -m src.train --test-season {test_year}")
    return joblib.load(path)


def predict(season: int, task: str, model_name: str = "logreg", trained_test_year: int = 2024, top_n: int = 25) -> pd.DataFrame:
    if task not in ("allstar", "allnba"):
        raise ValueError("--task must be one of: allstar, allnba")
    bundle = _load_model(task=task, model_name=model_name, test_year=trained_test_year)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    df = _load_dataset()
    df_season = df[df["Year"] == season].copy()
    if df_season.empty:
        raise ValueError(f"No rows for season={season}. Check data coverage.")

    X = df_season[feature_cols]
    proba = model.predict_proba(X)[:, 1]

    label_col = "is_allstar" if task == "allstar" else "is_allnba"

    out = df_season[["Year", "player_name"]].copy() if "player_name" in df_season.columns else df_season[["Year", "player_name_norm"]].copy()
    out["prob"] = proba
    if label_col in df_season.columns:
        out[label_col] = df_season[label_col].astype(int)

    out = out.sort_values("prob", ascending=False).head(top_n).reset_index(drop=True)
    return out


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Predict All-Star or All-NBA candidates for a season")
    p.add_argument("--season", type=int, required=True, help="Season end-year, e.g., 2024")
    p.add_argument("--task", type=str, required=True, choices=["allstar", "allnba"])
    p.add_argument("--model", type=str, default="logreg", choices=["logreg", "rf"], help="Which baseline model to use")
    p.add_argument("--trained-test-season", type=int, default=2024, help="Which training bundle to load")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--out", type=Path, default=None, help="Optional output path (csv)")
    args = p.parse_args(argv)

    out = predict(
        season=args.season,
        task=args.task,
        model_name=args.model,
        trained_test_year=args.trained_test_season,
        top_n=args.top,
    )

    # Print nicely
    print(out.to_string(index=False))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
