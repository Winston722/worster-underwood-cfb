from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["get_worster", "get_worster_rating", "NO_LOSS"]

# Sentinel for empty slots in the "teams that beat you" ladder. It must outrank
# every real win total in the descending sort: a team with no loss at a given
# depth is strictly better off than a team that lost to even the winningest
# opponent, so an undefeated team can't be mistaken for one that lost to a
# 0-win team.
NO_LOSS = np.iinfo(np.int16).max


def _fbs_teams(df: pd.DataFrame) -> set[str] | None:
    """
    Return the set of FBS team names in a raw games DataFrame, or None if the
    DataFrame carries no classification columns (every team is then treated as FBS).
    """
    df = df.rename(columns={
        "home_team": "homeTeam",
        "away_team": "awayTeam",
        "home_classification": "homeClassification",
        "away_classification": "awayClassification",
    })
    if not {"homeClassification", "awayClassification"}.issubset(df.columns):
        return None
    fbs_home = df.loc[df["homeClassification"] == "fbs", "homeTeam"]
    fbs_away = df.loc[df["awayClassification"] == "fbs", "awayTeam"]
    return set(fbs_home).union(fbs_away)


def _prepare_worster_schedule(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract ['winner', 'loser'] from a raw games DataFrame.
    Worster only needs win/loss outcomes — no margins required.
    """
    rename_map = {
        "home_team": "homeTeam",
        "away_team": "awayTeam",
        "home_points": "homePoints",
        "away_points": "awayPoints",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    raw = (
        df.reindex(columns=["homeTeam", "awayTeam", "homePoints", "awayPoints"])
        .dropna(subset=["homePoints", "awayPoints"])
        .reset_index(drop=True)
    )
    if raw.empty:
        return pd.DataFrame(columns=["winner", "loser"])

    assert not raw[["homeTeam", "awayTeam"]].isna().any().any(), "Null team name(s)."
    hp = pd.to_numeric(raw["homePoints"], errors="raise").to_numpy()
    ap = pd.to_numeric(raw["awayPoints"], errors="raise").to_numpy()
    margin = hp - ap
    # Drop ties: Worster is a pure win/loss system; a tie produces neither a win
    # nor a loss and can't be represented cleanly without fractional records.
    raw = raw[hp != ap].reset_index(drop=True)
    if raw.empty:
        return pd.DataFrame(columns=["winner", "loser"])
    hp = pd.to_numeric(raw["homePoints"], errors="raise").to_numpy()
    ap = pd.to_numeric(raw["awayPoints"], errors="raise").to_numpy()
    margin = hp - ap

    home_win = margin > 0
    winners = np.where(home_win, raw["homeTeam"].to_numpy(), raw["awayTeam"].to_numpy())
    losers = np.where(home_win, raw["awayTeam"].to_numpy(), raw["homeTeam"].to_numpy())
    return pd.DataFrame({"winner": winners, "loser": losers})


def create_team_metrics(
    schedule: pd.DataFrame,
    K: int = 15,
    prefix: str = "",
    fbs_teams: set[str] | None = None,
) -> pd.DataFrame:
    """
    Build résumé features for every team in the schedule.

    Team quality is measured in FBS wins only: a 10-win FCS team with one
    FBS win is worth the same as a 2-8 FBS team with one FBS win and one FCS win.
    wins/losses still report the full record.

    Columns produced (per team):
        {prefix}wins, {prefix}losses, {prefix}fbs_wins,
        {prefix}wins_from_1best  ... {prefix}wins_from_{K}best   (FBS win totals of beaten opponents, best-to-worst)
        {prefix}wins_from_1worst ... {prefix}wins_from_{K}worst  (FBS win totals of opponents who beat you, worst-to-best)

    Args:
        schedule:  DataFrame with ['winner', 'loser'] columns.
        K:         Depth of résumé ladder (default 15).
        prefix:    Column prefix, e.g. "ly_" for last-year features.
        fbs_teams: FBS team names for this season. None treats every team as FBS.
    """
    assert {"winner", "loser"}.issubset(schedule.columns), "schedule must have ['winner','loser']"
    n_games = len(schedule)
    if n_games == 0:
        cols = ["team", f"{prefix}wins", f"{prefix}losses", f"{prefix}fbs_wins"]
        for i in range(1, K + 1):
            cols += [f"{prefix}wins_from_{i}best", f"{prefix}wins_from_{i}worst"]
        return pd.DataFrame(columns=cols)

    both = pd.concat([schedule["winner"], schedule["loser"]], ignore_index=True)
    codes, teams = pd.factorize(both, sort=True)
    T = len(teams)
    win_codes = codes[:n_games]
    lose_codes = codes[n_games:]

    wins = np.bincount(win_codes, minlength=T).astype(np.int16)
    losses = np.bincount(lose_codes, minlength=T).astype(np.int16)
    if fbs_teams is None:
        fbs_wins = wins
    else:
        loser_is_fbs = np.isin(teams.to_numpy(), list(fbs_teams))[lose_codes]
        fbs_wins = np.bincount(win_codes[loser_is_fbs], minlength=T).astype(np.int16)

    # For each team: which opponents did they beat?
    order_w = np.argsort(win_codes, kind="mergesort")
    losers_sorted = lose_codes[order_w]
    ends_w = np.cumsum(wins)
    starts_w = np.concatenate(([0], ends_w[:-1]))
    beaten_lists = [losers_sorted[starts_w[i]:ends_w[i]] for i in range(T)]

    # For each team: which opponents beat them?
    order_l = np.argsort(lose_codes, kind="mergesort")
    winners_sorted = win_codes[order_l]
    ends_l = np.cumsum(losses)
    starts_l = np.concatenate(([0], ends_l[:-1]))
    lostto_lists = [winners_sorted[starts_l[i]:ends_l[i]] for i in range(T)]

    best = np.zeros((T, K), dtype=np.int16)
    worst = np.full((T, K), NO_LOSS, dtype=np.int16)
    for i in range(T):
        if beaten_lists[i].size:
            b = np.sort(fbs_wins[beaten_lists[i]])[::-1]  # descending: best beaten opponents first
            best[i, : min(K, b.size)] = b[:K]
        if lostto_lists[i].size:
            w = np.sort(fbs_wins[lostto_lists[i]])  # ascending: weakest teams that beat you first
            worst[i, : min(K, w.size)] = w[:K]

    data: dict = {
        "team": teams.to_numpy(),
        f"{prefix}wins": wins,
        f"{prefix}losses": losses,
        f"{prefix}fbs_wins": fbs_wins,
    }
    for i in range(1, K + 1):
        data[f"{prefix}wins_from_{i}best"] = best[:, i - 1]
        data[f"{prefix}wins_from_{i}worst"] = worst[:, i - 1]
    return pd.DataFrame(data)


def get_worster(
    df: pd.DataFrame,
    ly_df: pd.DataFrame,
    K: int = 15,
) -> pd.DataFrame:
    """
    Rank all teams by résumé, using last year's résumé as a tiebreaker.

    Sort priority: FBS wins → quality (FBS wins) of beaten/lost-to opponents
    at each depth (1 through K) → last year's equivalent metrics. The full
    record (wins/losses) is kept for display but doesn't affect the order.

    Args:
        df:    Current-season games DataFrame (from get_college_football_games).
        ly_df: Prior-season games DataFrame.
        K:     Résumé ladder depth (default 15).

    Returns:
        DataFrame with columns ['team', 'wins', 'losses', 'fbs_wins',
        'wins_from_1best', 'wins_from_1worst', ..., 'ly_wins', 'ly_losses',
        'ly_fbs_wins', 'ly_wins_from_1best', ...], sorted by the cascading résumé key.
    """
    cur_sched = _prepare_worster_schedule(df)
    ly_sched = _prepare_worster_schedule(ly_df)

    # Each season uses its own FBS membership, so teams moving up from FCS are
    # judged by the division they played in that year.
    cur_metrics = create_team_metrics(cur_sched, K=K, prefix="", fbs_teams=_fbs_teams(df))
    ly_metrics = create_team_metrics(ly_sched, K=K, prefix="ly_", fbs_teams=_fbs_teams(ly_df))

    joined = (
        cur_metrics.set_index("team")
        .join(ly_metrics.set_index("team"), how="left", validate="one_to_one")
        .reset_index()
    )

    # Fill NaNs for teams that didn't appear last year
    ly_cols = ["ly_wins", "ly_losses", "ly_fbs_wins"] + \
              [f"ly_wins_from_{i}best" for i in range(1, K + 1)] + \
              [f"ly_wins_from_{i}worst" for i in range(1, K + 1)]
    for c in ly_cols:
        if c in joined.columns:
            joined[c] = pd.to_numeric(joined[c], errors="coerce").fillna(0).astype(np.int16)

    # Enforce column order
    ordered_cols = ["team", "wins", "losses", "fbs_wins"]
    for i in range(1, K + 1):
        ordered_cols += [f"wins_from_{i}best", f"wins_from_{i}worst"]
    ordered_cols += ["ly_wins", "ly_losses", "ly_fbs_wins"]
    for i in range(1, K + 1):
        ordered_cols += [f"ly_wins_from_{i}best", f"ly_wins_from_{i}worst"]
    joined = joined.reindex(columns=ordered_cols)

    return joined.sort_values(by=_sort_cols(K), ascending=False, kind="mergesort").reset_index(drop=True)


def _sort_cols(K: int) -> list[str]:
    """Cascading résumé sort key (all descending), shared by ranking and rating."""
    cols = ["fbs_wins"]
    for i in range(1, K + 1):
        cols += [f"wins_from_{i}best", f"wins_from_{i}worst"]
    cols += ["ly_fbs_wins"]
    for i in range(1, K + 1):
        cols += [f"ly_wins_from_{i}best", f"ly_wins_from_{i}worst"]
    return cols


def get_worster_rating(worster: pd.DataFrame, K: int = 15, r: float = 0.85) -> pd.Series:
    """
    Convert a sorted Worster DataFrame into a continuous rating on [-30, +30].

    For each adjacent pair of teams, finds the first sort column where they
    differ (depth d, 0-indexed: d=0 is 'fbs_wins'). Assigns a raw gap of r^d,
    so teams separated by FBS wins get the largest gap and teams separated deep
    in the résumé ladder get a much smaller gap.

    Raw gaps are normalized to sum to 60, then stacked from the top so the
    best team scores +30 and the worst scores -30.

    r=1 produces a uniform linear scale (every adjacent gap is equal),
    equivalent to evenly spacing teams by rank. Lower r produces steeper
    tier separation.

    Args:
        worster: Sorted Worster DataFrame (output of get_worster or FBS-filtered
                 subset), already in descending rank order.
        K:       Résumé ladder depth — must match the K used to produce the DataFrame.
        r:       Decay rate (0 < r <= 1). Default 0.85.
    """
    assert 0 < r <= 1, "r must be in (0, 1]"

    sort_cols = [c for c in _sort_cols(K) if c in worster.columns]

    n = len(worster)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([0.0], index=worster.index)

    vals = worster[sort_cols].to_numpy()
    raw_gaps = np.zeros(n - 1)
    for i in range(n - 1):
        for d in range(len(sort_cols)):
            if vals[i, d] != vals[i + 1, d]:
                raw_gaps[i] = r ** d
                break
        # Pairs identical on all columns get gap 0 (same tier)

    total = raw_gaps.sum()
    scaled_gaps = raw_gaps * 60.0 / total if total > 0 else np.zeros(n - 1)

    scores = np.empty(n)
    scores[0] = 30.0
    for i in range(1, n):
        scores[i] = scores[i - 1] - scaled_gaps[i - 1]

    return pd.Series(scores, index=worster.index)
