from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib

from .config import DATASET_OUT, MODELS_DIR, PROCESSED_DIR, TRAIN_REPORT_OUT
from .io_utils import ensure_dir


@dataclass
class TrainResult:
    task: str
    model_name: str
    train_years: tuple[int, int]
    test_years: tuple[int, int]
    auc: float


def _load_dataset() -> pd.DataFrame:
    if DATASET_OUT.exists():
        try:
            return pd.read_parquet(DATASET_OUT)
        except Exception:
            pass
    csv_fallback = DATASET_OUT.with_suffix(".csv")
    if csv_fallback.exists():
        return pd.read_csv(csv_fallback)
    raise FileNotFoundError(
        f"Dataset not found. Run: python -m src.build_dataset\nExpected: {DATASET_OUT} (or .csv fallback)"
    )


def _time_split(df: pd.DataFrame, test_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["Year"] < test_year].copy()
    test = df[df["Year"] == test_year].copy()
    if train.empty or test.empty:
        raise ValueError(f"Bad split: train rows={len(train)} test rows={len(test)} for test_year={test_year}")
    return train, test


def _get_feature_cols(df: pd.DataFrame) -> list[str]:
    # Use numeric columns except labels and Year
    exclude = {"is_allstar", "is_allnba", "Year"}
    # also exclude inspection fields
    exclude |= {"player_name", "player_name_norm", "allnba_team"}
    numeric = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return numeric


def _make_model(model_name: str) -> Pipeline:
    if model_name == "logreg":
        clf = LogisticRegression(max_iter=2000, n_jobs=None, class_weight="balanced")
        scaler = StandardScaler(with_mean=False)
    elif model_name == "rf":
        clf = RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
        scaler = "passthrough"
    else:
        raise KeyError(model_name)

    # Simple numeric pipeline: impute then scale (for logreg)
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]
    )

    pre = ColumnTransformer(
        transformers=[("num", num_pipe, "__NUMERIC__")],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    return pipe


def train(task: str, test_year: int = 2024) -> list[TrainResult]:
    df = _load_dataset()
    if task not in ("allstar", "allnba"):
        raise ValueError("task must be one of: allstar, allnba")
    label = "is_allstar" if task == "allstar" else "is_allnba"

    # Keep rows with label present (should be all)
    df = df.dropna(subset=[label]).copy()

    train_df, test_df = _time_split(df, test_year=test_year)

    X_cols = _get_feature_cols(df)
    if not X_cols:
        raise ValueError("No numeric features detected. Check input CSV schemas.")

    X_train = train_df[X_cols]
    y_train = train_df[label].astype(int)
    X_test = test_df[X_cols]
    y_test = test_df[label].astype(int)

    ensure_dir(MODELS_DIR)
    ensure_dir(PROCESSED_DIR)

    results: list[TrainResult] = []
    for model_name in ["logreg", "rf"]:
        pipe = _make_model(model_name)
        # Inject numeric column list into ColumnTransformer
        pipe.named_steps["pre"].transformers = [("num", pipe.named_steps["pre"].transformers[0][1], X_cols)]

        pipe.fit(X_train, y_train)

        # Probabilities for AUC
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            proba = pipe.predict_proba(X_test)[:, 1]
        else:
            proba = pipe.decision_function(X_test)

        auc = roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else float("nan")

        out_path = MODELS_DIR / f"{task}_{model_name}_testyear{test_year}.joblib"
        joblib.dump(
            {
                "task": task,
                "label": label,
                "test_year": test_year,
                "feature_cols": X_cols,
                "model": pipe,
            },
            out_path,
        )

        results.append(
            TrainResult(
                task=task,
                model_name=model_name,
                train_years=(int(train_df["Year"].min()), int(train_df["Year"].max())),
                test_years=(int(test_df["Year"].min()), int(test_df["Year"].max())),
                auc=float(auc),
            )
        )

    return results


def write_report(all_results: list[TrainResult], path: Path) -> None:
    lines = [
        "# Training summary\n",
        "Baseline models trained with time-based split (train: < test year; test: == test year).\n",
        "\n",
        "| Task | Model | Train years | Test year | AUC |\n",
        "|---|---|---:|---:|---:|\n",
    ]
    for r in all_results:
        lines.append(
            f"| {r.task} | {r.model_name} | {r.train_years[0]}–{r.train_years[1]} | {r.test_years[0]} | {r.auc:.4f} |\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Train baseline honors classifiers")
    p.add_argument("--test-season", type=int, default=2024, help="Season end-year to hold out for evaluation")
    args = p.parse_args(argv)

    all_results: list[TrainResult] = []
    for task in ["allstar", "allnba"]:
        res = train(task=task, test_year=args.test_season)
        all_results.extend(res)

    ensure_dir(TRAIN_REPORT_OUT.parent)
    write_report(all_results, TRAIN_REPORT_OUT)
    print(f"Wrote: {TRAIN_REPORT_OUT}")


if __name__ == "__main__":
    main()
