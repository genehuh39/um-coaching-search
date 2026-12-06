"""
Pull coach and team data from the CollegeFootballData.com (CFBD) API and turn it
into model metrics, replacing the hand-entered and Gemini-supplied numbers.

API key: set CFBD_API_KEY, or put the key alone in ~/.cfbd_key (chmod 600).
Get a free key (1,000 calls/month) at https://collegefootballdata.com/key.
Every response is cached in ./cfbd_cache. A full run costs about 50 calls the
first time and almost none after that. Current-season files are refreshed after
12 hours. Delete the folder to force a full refresh.

What comes from CFBD:
  p4_win_shrunk  /coaches seasons, P4 conferences only, shrunk toward .500
  win_2026       /coaches 2026 season (all games played so far, incl. title games)
  srs_2026       /ratings/srs for the coach's 2026 team
  program_lift   /coaches stints + /records for the year before each takeover
  recruit_pct    /recruiting/teams: national percentile among FBS (classes he signed)
  recruit_lift   /recruiting/teams: his class points minus the program's prior 3 classes
  portal_pct     /player/portal: mean top-15 incoming transfer rating, FBS percentile
  wat            /talent + /records: wins above what roster talent predicts, per season
"""
from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

BASE = "https://api.collegefootballdata.com"
CACHE = pathlib.Path(os.environ.get("CFBD_CACHE_DIR", pathlib.Path(__file__).with_name("cfbd_cache")))
CURRENT = 2026
CURRENT_TTL_HOURS = 12
CALLS = {"live": 0, "cached": 0}

P4_ALWAYS = {"SEC", "Big Ten", "Big 12", "ACC"}
PORTAL_TOP_N = 15
STAR_TO_RATING = {5: 0.98, 4: 0.92, 3: 0.86, 2: 0.80, 1: 0.75}
RECENT_SEASONS = 4    # WAT / portal look-back
RECENT_CLASSES = 4    # recruiting look-back


# ----------------------------------------------------------------------------
# HTTP + cache
# ----------------------------------------------------------------------------
def _api_key() -> str | None:
    k = os.environ.get("CFBD_API_KEY")
    if not k:
        p = pathlib.Path.home() / ".cfbd_key"
        if p.exists():
            k = p.read_text().strip()
    return k or None


def cache_path(path: str, params: dict) -> pathlib.Path:
    tag = "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    return CACHE / f"{path.strip('/').replace('/', '_')}__{tag}.json"


def get(path: str, **params):
    params = {k: v for k, v in params.items() if v is not None}
    f = cache_path(path, params)
    stale = (int(params.get("year") or 0) >= CURRENT and f.exists()   # current/next-year data keeps changing
             and time.time() - f.stat().st_mtime > CURRENT_TTL_HOURS * 3600)
    if f.exists() and not stale:
        CALLS["cached"] += 1
        return json.loads(f.read_text())

    key = _api_key()
    if not key:
        raise SystemExit("No CFBD API key found. Set CFBD_API_KEY or save the key in ~/.cfbd_key")
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}",
                                               "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise SystemExit("CFBD rejected the API key (401). Check the key.") from None
        if e.code == 429:
            raise SystemExit("CFBD monthly call limit reached (429).") from None
        raise
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data))
    CALLS["live"] += 1
    return data


# ----------------------------------------------------------------------------
# Basic tables
# ----------------------------------------------------------------------------
def is_p4(conf: str | None, year: int) -> bool:
    if conf in P4_ALWAYS:
        return True
    return conf == "Pac-12" and year <= 2023      # Pac-12 counted as P4 through 2023


_records_memo: dict[int, pd.DataFrame] = {}


def records(year: int) -> pd.DataFrame:
    if year not in _records_memo:
        rows = get("/records", year=year)
        _records_memo[year] = pd.DataFrame([{
            "team": r["team"], "classification": (r.get("classification") or "").lower(),
            "conference": r.get("conference"),
            "games": r["total"]["games"], "wins": r["total"]["wins"], "losses": r["total"]["losses"],
        } for r in rows])
    return _records_memo[year]


def fbs_teams(year: int) -> set[str]:
    r = records(min(year, CURRENT))
    return set(r.loc[r.classification == "fbs", "team"])


def coach_seasons(full_name: str) -> pd.DataFrame:
    first, last = full_name.split(" ", 1)
    rows = get("/coaches", lastName=last)
    hits = [c for c in rows if c["firstName"].lower()[:3] == first.lower()[:3]]
    if len(hits) != 1:
        found = [f'{c["firstName"]} {c["lastName"]}' for c in rows]
        raise SystemExit(f"Coach lookup for {full_name!r} matched {len(hits)} entries: {found}")
    s = pd.DataFrame(hits[0]["seasons"])
    # CFBD doesn't total coach records until a season ends. For the current season,
    # take the team's record (assumes he coached every game, true for this pool).
    for i, row in s[(s.year == CURRENT) & (s.games.fillna(0) == 0)].iterrows():
        t = records(CURRENT)
        t = t[t.team == row.school]
        if not t.empty:
            s.loc[i, ["games", "wins", "losses"]] = t[["games", "wins", "losses"]].iloc[0].values
    s = s[s["games"].fillna(0) > 0].sort_values("year").reset_index(drop=True)
    return s[["year", "school", "conference", "games", "wins", "losses", "srs"]]


def stints(seasons: pd.DataFrame) -> list[pd.DataFrame]:
    """Split seasons into consecutive runs at the same school."""
    out, cur = [], [0]
    for i in range(1, len(seasons)):
        a, b = seasons.iloc[i - 1], seasons.iloc[i]
        if b.school == a.school and b.year == a.year + 1:
            cur.append(i)
        else:
            out.append(seasons.iloc[cur]); cur = [i]
    out.append(seasons.iloc[cur])
    return out


def full_seasons(seasons: pd.DataFrame) -> pd.DataFrame:
    """Drop partial (interim / mid-season) years: the coach must have coached 60% of the team's games."""
    keep = []
    for _, s in seasons.iterrows():
        r = records(int(s.year))
        tg = r.loc[r.team == s.school, "games"]
        keep.append(tg.empty or s.games >= 0.6 * tg.iloc[0])
    return seasons[np.array(keep, dtype=bool)] if keep else seasons.iloc[0:0]


# ----------------------------------------------------------------------------
# Metric builders
# ----------------------------------------------------------------------------
def headroom_lift(before: float, after: float) -> float:
    d = after - before
    return d / (1 - before) if d >= 0 else d / before


def program_lift(seasons: pd.DataFrame) -> tuple[float, list[str]]:
    lifts, notes = [], []
    for st in stints(seasons):
        school, y0 = st.school.iloc[0], int(st.year.iloc[0])
        prev = records(y0 - 1)
        row = prev[prev.team == school]
        if row.empty or row.games.iloc[0] == 0:
            notes.append(f"{school} {y0}: no prior-year record, skipped")
            continue
        before = row.wins.iloc[0] / row.games.iloc[0]
        after = st.wins.sum() / st.games.sum()
        lifts.append(headroom_lift(before, after))
        notes.append(f"{school} {y0 - 1} {before:.3f} -> {after:.3f} ({lifts[-1]:+.2f})")
    return (float(np.mean(lifts)) if lifts else np.nan), notes


_talent_memo: dict[int, tuple[dict, float, float]] = {}


def talent_model(year: int):
    """Fit FBS win% ~ talent for one season. Returns (talent by team, intercept, slope)."""
    if year not in _talent_memo:
        tal = pd.DataFrame(get("/talent", year=year))
        tal["talent"] = pd.to_numeric(tal["talent"], errors="coerce")
        rec = records(year)
        df = rec[(rec.classification == "fbs") & (rec.games > 0)].merge(tal[["team", "talent"]], on="team").dropna()
        slope, intercept = np.polyfit(df.talent, df.wins / df.games, 1)
        _talent_memo[year] = (dict(zip(tal.team, tal.talent)), intercept, slope)
    return _talent_memo[year]


def wins_above_talent(seasons: pd.DataFrame) -> tuple[float, list[str]]:
    vals, notes = [], []
    for _, s in full_seasons(seasons).tail(RECENT_SEASONS).iterrows():
        tmap, a, b = talent_model(int(s.year))
        t = tmap.get(s.school)
        if t is None or np.isnan(t):
            notes.append(f"{s.school} {s.year}: no talent rating, skipped"); continue
        exp = float(np.clip(a + b * t, 0, 1)) * s.games
        vals.append(s.wins - exp)
        notes.append(f"{s.school} {s.year}: {s.wins}-{s.losses} vs {exp:.1f} expected ({vals[-1]:+.1f})")
    return (float(np.mean(vals)) if vals else np.nan), notes


_recruit_memo: dict[int, pd.DataFrame] = {}


def recruiting_year(year: int) -> pd.DataFrame:
    if year not in _recruit_memo:
        df = pd.DataFrame(get("/recruiting/teams", year=year))
        if df.empty:      # team ranking not published yet: rebuild it from player ratings
            df = rebuilt_class_points(year)
            if df.empty:
                _recruit_memo[year] = pd.DataFrame(columns=["points", "pct"], dtype=float)
                return _recruit_memo[year]
        df["points"] = pd.to_numeric(df["points"], errors="coerce")
        df = df[df.team.isin(fbs_teams(year))].dropna(subset=["points"])
        df["pct"] = df.points.rank(pct=True)
        _recruit_memo[year] = df.set_index("team")
    return _recruit_memo[year]


REBUILT_CLASSES: dict[int, str] = {}   # year -> calibration note, for the evidence printout


def _raw_class_score(year: int, base=75.0, lam=12.0) -> pd.Series:
    """Gaussian-weighted sum of (247 Composite rating x100 - base), best recruit first.
    base=75, lam=12 reproduced 2026 published team points at r=0.98 (offset removed by calibration)."""
    p = pd.DataFrame(get("/recruiting/players", year=year, classification="HighSchool"))
    if p.empty:
        return pd.Series(dtype=float)
    p = p.dropna(subset=["committedTo", "rating"])
    out = {}
    for team, g in p.groupby("committedTo"):
        r = np.sort(g.rating.astype(float).values)[::-1] * 100
        n = np.arange(len(r))
        out[team] = ((r - base) * np.exp(-(n / lam) ** 2)).sum()
    return pd.Series(out)


def rebuilt_class_points(year: int) -> pd.DataFrame:
    """Estimate team points for a class CFBD hasn't ranked, calibrated on the prior year's published points."""
    raw = _raw_class_score(year)
    if raw.empty:
        return pd.DataFrame()
    pub = recruiting_year(year - 1).points
    prev = _raw_class_score(year - 1).reindex(pub.index).dropna()
    b, a = np.polyfit(prev, pub[prev.index], 1)
    resid = pub[prev.index] - (a + b * prev)
    r = np.corrcoef(prev, pub[prev.index])[0, 1]
    REBUILT_CLASSES[year] = (f"{year} class rebuilt from player ratings (not yet ranked by CFBD); "
                             f"method matched {year - 1} published points at r={r:.3f}, error sd {resid.std():.1f} pts")
    return pd.DataFrame({"team": raw.index, "points": a + b * raw.values})


def attributed_classes(st: pd.DataFrame) -> list[int]:
    """Class Y+1 is signed during season Y. If he left after his last season, that class is the successor's."""
    years = list(st.year.astype(int))
    if years[-1] < CURRENT:
        years = years[:-1]
    return [y + 1 for y in years]


def recruiting(seasons: pd.DataFrame) -> tuple[float, float, list[str]]:
    pcts, deltas, weights, notes = [], [], [], []
    for st in stints(seasons):
        school = st.school.iloc[0]
        mine = [y for y in attributed_classes(st) if y <= CURRENT + 1]
        if not mine:
            continue
        pts = [recruiting_year(y).points.get(school, np.nan) for y in mine]
        pct = [recruiting_year(y).pct.get(school, np.nan) for y in mine]
        base_years = range(mine[0] - 3, mine[0])
        base = [recruiting_year(y).points.get(school, np.nan) for y in base_years]
        pcts += list(zip(mine, pct))
        if not np.all(np.isnan(base)) and not np.all(np.isnan(pts)):
            d = np.nanmean(pts) - np.nanmean(base)
            deltas.append(d); weights.append(len(mine))
            notes.append(f"{school} classes {mine[0]}-{mine[-1]}: {np.nanmean(pts):.0f} pts vs "
                         f"{np.nanmean(base):.0f} prior ({d:+.0f})")
    recent = [p for _, p in sorted(pcts)[-RECENT_CLASSES:] if not np.isnan(p)]
    pct = float(np.mean(recent)) if recent else np.nan
    lift = float(np.average(deltas, weights=weights)) if deltas else np.nan
    return pct, lift, notes


_portal_memo: dict[int, pd.Series] = {}


def portal_year(year: int) -> pd.Series:
    """FBS percentile of each school's mean top-N incoming transfer rating."""
    if year not in _portal_memo:
        df = pd.DataFrame(get("/player/portal", year=year))
        if df.empty:
            _portal_memo[year] = pd.Series(dtype=float); return _portal_memo[year]
        df["r"] = pd.to_numeric(df.get("rating"), errors="coerce")
        df["r"] = df["r"].fillna(pd.to_numeric(df.get("stars"), errors="coerce").map(STAR_TO_RATING))
        df = df[df.destination.isin(fbs_teams(year))].dropna(subset=["r"])
        score = df.groupby("destination").r.apply(lambda s: s.nlargest(PORTAL_TOP_N).mean())
        _portal_memo[year] = score.rank(pct=True)
    return _portal_memo[year]


def portal(seasons: pd.DataFrame) -> tuple[float, list[str]]:
    vals, notes = [], []
    for _, s in full_seasons(seasons[seasons.year >= 2021]).tail(RECENT_SEASONS).iterrows():
        p = portal_year(int(s.year)).get(s.school, np.nan)
        if not np.isnan(p):
            vals.append(p); notes.append(f"{s.school} {s.year}: {p:.0%} percentile")
    return (float(np.mean(vals)) if vals else np.nan), notes


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def derive(names: list[str], prior_p=0.5, prior_k=20) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Return one row of CFBD-derived metrics per coach, plus evidence notes for auditing."""
    srs_cur = {r["team"]: r["rating"] for r in get("/ratings/srs", year=CURRENT)}
    rows, evidence = {}, {}
    for n in names:
        s = coach_seasons(n)
        fbs = s[np.array([sch in fbs_teams(int(y)) for sch, y in zip(s.school, s.year)], dtype=bool)]
        p4 = fbs[np.array([is_p4(c, int(y)) for c, y in zip(fbs.conference, fbs.year)], dtype=bool)]
        w, g = int(p4.wins.sum()), int(p4.games.sum())
        cur = fbs[fbs.year == CURRENT]
        lift, lift_notes = program_lift(fbs)
        wat, wat_notes = wins_above_talent(fbs)
        rpct, rlift, rec_notes = recruiting(fbs)
        ppct, portal_notes = portal(fbs)
        rows[n] = dict(
            p4_w=w, p4_l=g - w,
            p4_win_shrunk=(w + prior_p * prior_k) / (g + prior_k),
            win_2026=(cur.wins.sum() / cur.games.sum()) if len(cur) else np.nan,
            srs_2026=srs_cur.get(cur.school.iloc[0], np.nan) if len(cur) else np.nan,
            program_lift=lift, recruit_pct=rpct, recruit_lift=rlift, portal_pct=ppct, wat=wat,
        )
        evidence[n] = (
            [f"FBS seasons: " + ", ".join(f"{r.year} {r.school} {r.wins}-{r.losses}" for r in fbs.itertuples())]
            + [f"P4 record {w}-{g - w}"] + lift_notes + wat_notes + rec_notes + portal_notes
        )
    if REBUILT_CLASSES:
        evidence["Data notes"] = list(REBUILT_CLASSES.values())
    return pd.DataFrame(rows).T, evidence
