from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    ALLNBA_CSV,
    ALLSTAR_CSV,
    DATASET_OUT,
    PROCESSED_DIR,
    ROSTER_STATS_CSV,
    TEAM_RATINGS_CSV,
)
from .io_utils import ensure_dir, read_csv
from .normalize import normalize_name


@dataclass
class MatchStats:
    label_rows: int
    matched_rows: int

    @property
    def match_rate(self) -> float:
        return 0.0 if self.label_rows == 0 else self.matched_rows / self.label_rows


_SEASON_RE = re.compile(r"^(\d{4})\D+(\d{2})$")


def season_str_to_end_year(season: str) -> Optional[int]:
    """Convert e.g. '2023-24' -> 2024."""
    if season is None or (isinstance(season, float) and np.isnan(season)):
        return None
    s = str(season).strip()
    m = _SEASON_RE.match(s)
    if not m:
        return None
    start = int(m.group(1))
    end2 = int(m.group(2))
    # 1999-00 style
    end = (start // 100) * 100 + end2
    if end < start:
        end += 100
    return end


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    raise KeyError(f"Could not find any of columns {candidates} in df columns={list(df.columns)}")


def _prep_roster_stats() -> Tuple[pd.DataFrame, list[str]]:
    rs = read_csv(ROSTER_STATS_CSV)

    year_col = _find_col(rs, ["Year", "year", "season_end_year"])
    player_col = _find_col(rs, ["Player", "player", "player_name", "name"])

    rs = rs.copy()
    rs["Year"] = rs[year_col].astype(int)
    rs["player_name"] = rs[player_col].astype(str)
    rs["player_name_norm"] = rs["player_name"].map(normalize_name)

    # Drop aggregate rows if present
    rs = rs[rs["player_name_norm"] != "team totals"].copy()

    # Identify numeric feature columns (exclude obvious identifiers)
    exclude = {
        year_col,
        player_col,
        "Year",
        "player_name",
        "player_name_norm",
    }
    # Add common non-feature columns if present (identifiers/categoricals)
    for c in ["Team", "Tm", "Pos", "Position", "GS", "Awards"]:
        if c in rs.columns:
            exclude.add(c)

    # Treat all remaining columns (non-excluded) as candidate numeric features; we'll coerce later.
    numeric_cols = [c for c in rs.columns if c not in exclude]

    # keep some identifiers if available
    keep = ["Year", "player_name", "player_name_norm"]
    for c in ["Team", "Tm", "Pos", "Position", "Age", "GS"]:
        if c in rs.columns:
            keep.append(c)
    rs = rs[keep + numeric_cols]

    # Coerce all feature-like columns to numeric when possible (some CSVs are typed as strings)
    for c in rs.columns:
        if c in {"Year", "player_name", "player_name_norm", "Team", "Tm", "Pos", "Position", "Awards"}:
            continue
        rs[c] = pd.to_numeric(rs[c], errors="coerce")

    return rs, numeric_cols


def _prep_team_ratings() -> pd.DataFrame:
    tr = read_csv(TEAM_RATINGS_CSV)
    year_col = _find_col(tr, ["Year", "year", "season_end_year"])

    tr = tr.copy()
    tr["Year"] = tr[year_col].astype(int)

    # Team column name varies
    team_col = None
    for cand in ["Team", "Tm", "TEAM", "team"]:
        if cand in tr.columns:
            team_col = cand
            break
    if team_col is None:
        raise KeyError("team_ratings_data.csv must contain a team column like Team/Tm")

    tr["Team"] = tr[team_col].astype(str)

    # numeric features
    exclude = {year_col, "Year", team_col, "Team"}
    num_cols = [c for c in tr.columns if c not in exclude and pd.api.types.is_numeric_dtype(tr[c])]

    tr = tr[["Year", "Team"] + num_cols].drop_duplicates(subset=["Year", "Team"])
    # prefix to avoid collisions
    tr = tr.rename(columns={c: f"team_{c}" for c in num_cols})
    return tr


def _prep_allstar_labels() -> pd.DataFrame:
    a = read_csv(ALLSTAR_CSV)
    year_col = _find_col(a, ["Year", "year"])
    player_col = _find_col(a, ["Player", "player", "player_name", "name"])

    a = a.copy()
    a["Year"] = a[year_col].astype(int)
    a["player_name"] = a[player_col].astype(str)
    a["player_name_norm"] = a["player_name"].map(normalize_name)
    a["is_allstar"] = 1

    return a[["Year", "player_name_norm", "is_allstar"]].drop_duplicates()


def _prep_allnba_labels() -> pd.DataFrame:
    n = read_csv(ALLNBA_CSV)

    season_col = None
    for cand in ["Season", "season", "SEASON"]:
        if cand in n.columns:
            season_col = cand
            break
    if season_col is None:
        # maybe already Year
        year_col = _find_col(n, ["Year", "year"])
        n = n.copy()
        n["Year"] = n[year_col].astype(int)
    else:
        n = n.copy()
        n["Year"] = n[season_col].map(season_str_to_end_year)

    # allnba_data.csv is stored as one row per team with player columns (often unnamed)
    # Example header: Season,Lg,Tm,Voting,,,,,
    # We'll melt unnamed columns into long format.
    if any(c.lower() in {"player", "player_name", "name"} for c in n.columns.str.lower()):
        player_col = _find_col(n, ["Player", "player", "player_name", "name"])
        long = n[["Year", player_col, "Tm"]].rename(columns={player_col: "player_name"})
        long["player_name"] = long["player_name"].astype(str)
        long["player_name_norm"] = long["player_name"].map(normalize_name)
        long["allnba_team"] = n.get("Tm")
        n_long = long
    else:
        id_cols = [c for c in ["Year", "Season", "Lg", "Tm", "Voting"] if c in n.columns]
        value_cols = [c for c in n.columns if c not in id_cols]
        # ignore fully empty columns
        n2 = n.copy()
        n_long = n2.melt(id_vars=["Year", "Tm"], value_vars=value_cols, value_name="player_name")
        n_long = n_long.dropna(subset=["player_name"])
        n_long["player_name"] = n_long["player_name"].astype(str)
        n_long["player_name_norm"] = n_long["player_name"].map(normalize_name)
        n_long["allnba_team"] = n_long["Tm"].astype(str)
        n_long = n_long[["Year", "player_name_norm", "allnba_team"]]

    n_long["is_allnba"] = 1

    out = (
        n_long[["Year", "player_name_norm", "is_allnba", "allnba_team"]]
        .dropna(subset=["Year", "player_name_norm"])
        .drop_duplicates(subset=["Year", "player_name_norm"])
    )
    out["Year"] = out["Year"].astype(int)
    return out


def _label_match_stats(base: pd.DataFrame, labels: pd.DataFrame, label_col: str) -> MatchStats:
    # labels unique per (Year, name)
    label_rows = int(labels.shape[0])
    merged = labels.merge(
        base[["Year", "player_name_norm"]].drop_duplicates(),
        on=["Year", "player_name_norm"],
        how="inner",
    )
    matched_rows = int(merged.shape[0])
    return MatchStats(label_rows=label_rows, matched_rows=matched_rows)


def build_dataset(write_parquet: bool = True) -> pd.DataFrame:
    roster, _numeric_cols = _prep_roster_stats()

    # join team context if roster has Team-like column
    if "Team" in roster.columns:
        team_ratings = _prep_team_ratings()
        roster = roster.merge(team_ratings, on=["Year", "Team"], how="left")

    allstar = _prep_allstar_labels()
    allnba = _prep_allnba_labels()

    # Match rate logging (best-effort)
    ms_as = _label_match_stats(roster, allstar, "is_allstar")
    ms_an = _label_match_stats(roster, allnba, "is_allnba")

    print(
        f"All-Star label match: {ms_as.matched_rows}/{ms_as.label_rows} = {ms_as.match_rate:.1%}"
    )
    print(
        f"All-NBA label match: {ms_an.matched_rows}/{ms_an.label_rows} = {ms_an.match_rate:.1%}"
    )

    df = roster.merge(allstar, on=["Year", "player_name_norm"], how="left")
    df = df.merge(allnba, on=["Year", "player_name_norm"], how="left")

    df["is_allstar"] = df["is_allstar"].fillna(0).astype(int)
    df["is_allnba"] = df["is_allnba"].fillna(0).astype(int)

    if "allnba_team" in df.columns:
        df["allnba_team"] = df["allnba_team"].where(df["is_allnba"] == 1, None)

    ensure_dir(PROCESSED_DIR)
    if write_parquet:
        try:
            df.to_parquet(DATASET_OUT, index=False)
            print(f"Wrote: {DATASET_OUT}")
        except Exception as e:
            # Parquet engine may not be installed; fall back to csv
            out_csv = DATASET_OUT.with_suffix(".csv")
            df.to_csv(out_csv, index=False)
            print(f"Parquet write failed ({e}); wrote CSV instead: {out_csv}")

    return df


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Build season-level player dataset with honors labels")
    p.add_argument("--no-write", action="store_true", help="Do not write outputs")
    args = p.parse_args(argv)

    build_dataset(write_parquet=not args.no_write)


if __name__ == "__main__":
    main()
