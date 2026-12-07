"""
Michigan head-coach candidate model (revised), as of 2026-12-07.

What changed from the original Gemini script:
  1. Every input comes with a source tag and an uncertainty (sd). The Monte Carlo
     varies the inputs as well as the weights.
  2. Min-max normalization (which with 3 candidates always gives 0 and 1 to the
     extremes) is replaced by fixed anchor scales. A 0.3-point SRS gap no longer
     moves 10% of the score, and adding a candidate does not change anyone else's score.
  3. Career "FBS win %" becomes Power-4 win % shrunk toward .500, which accounts
     for level of competition and sample size.
  4. One-season "turnaround delta" (which penalized DeBoer for taking over a
     good program) becomes career program lift adjusted for the room to improve.
  5. Subjective "P4 playoff pedigree" becomes a points score built from countable
     results (CFP appearances and wins, conference titles).
  6. The winning metrics overlapped heavily. Their combined weight is cut.
  7. How good a coach is (quality) and whether Michigan can actually hire him
     (attainability) are modeled separately and then combined.
  8. Small fixes: a candidate with zero simulated wins still appears in the
     output, the modern RNG is used, and the code checks that weights sum to 1.

Edit CANDIDATES / ATTAINABILITY / WEIGHTS below. Add coaches by adding rows.

Run:  python3 coach_model.py          # manual inputs (below)
      python3 coach_model.py --cfbd   # pull records, SRS, recruiting, portal, talent from
                                      # CollegeFootballData.com (see cfbd_data.py for the key)
"""
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_SIM = 20_000

# --------------------------------------------------------------------------
# 1. RAW INPUTS
# Source tags:  V  = checked against Dec 2026 reporting
#               R  = rebuilt from season records (check before relying on it)
#               G  = Gemini's number, not checked (kept, with wide sd)
#               J  = analyst judgment / assumption
# --------------------------------------------------------------------------
CANDIDATES = {
    "Kalen DeBoer": dict(
        # Power-4 record: UW 25-3 (2022-23) + Alabama 29-11 (2024-26)            [R]
        p4_w=54, p4_l=14,
        win_2026=9 / 12,                 # 9-3 regular season                   [V]
        srs_2026=21.9, srs_sd=0.0,       # CFBD /ratings/srs 2026 (12/7)               [V]
        # Lift at each FBS takeover: Fresno 2019 .333 -> .667, UW 2021 .333 -> .893,
        # Alabama 2023 .857 -> .725                                              [R]
        takeovers=[(0.333, 0.667), (0.333, 0.893), (0.857, 0.725)],
        # CFP: 2 apps, 2 wins, 1 title game. 1 P4 title (Pac-12 '23). 1 P4 title-game loss (SEC '25)  [R]
        cfp_apps=2, cfp_wins=2, natl_title_games=1, p4_titles=1, g5_titles=0, p4_title_game_losses=1,
        hs_recruiting=8.5, portal=7.0, wat=-0.8,                                 # [G]
        # Year-1 cost to Michigan ($M): ~13 salary + $10M buyout owed to Alabama  [V/J]
        cost_y1=23.0, cost_sd=1.5,
    ),
    "Bob Chesney": dict(
        p4_w=10, p4_l=2,                 # UCLA 2026 only (JMU = Sun Belt)       [V]
        win_2026=10 / 13,                # 10-3 incl. Big Ten title game loss to Indiana  [CFBD]
        srs_2026=11.6, srs_sd=0.0,       # CFBD /ratings/srs 2026 (12/7)               [V]
        # JMU 2023 .846 -> .778, UCLA 2025 .250 -> .833                          [R/V]
        takeovers=[(0.846, 0.778), (0.250, 0.833)],
        # CFP: JMU 2025 (0-1). Sun Belt title 2025. Lost 2026 B1G title game 31-21; Sun Bowl  [R/CFBD]
        cfp_apps=1, cfp_wins=0, natl_title_games=0, p4_titles=0, g5_titles=1, p4_title_game_losses=1,
        hs_recruiting=8.0, portal=9.0, wat=2.6,                                  # [G]
        # ~11.5 salary + ~$8M departure fee (old contract; new terms not reported) [V/J]
        cost_y1=19.5, cost_sd=3.0,
    ),
    "Jake Dickert": dict(
        # P4: WSU 2021-23 15-16 (Pac-12) + Wake 2025-26 21-5                     [CFBD]
        p4_w=36, p4_l=21,
        win_2026=12 / 13,                # 12-1 incl. ACC title game win         [user, 12/5]
        srs_2026=16.8, srs_sd=0.0,       # CFBD /ratings/srs 2026 (12/7)               [V]
        # WSU 2020 .250 -> .535, Wake 2024 .333 -> .808                          [CFBD]
        takeovers=[(0.250, 0.535), (0.333, 0.808)],
        # Won 2026 ACC title. CFP No. 4 seed with a first-round bye (bracket 12/6)  [V]
        cfp_apps=1, cfp_wins=0, natl_title_games=0, p4_titles=1, g5_titles=0, p4_title_game_losses=0,
        hs_recruiting=6.5, portal=9.2, wat=3.8,                                  # [G]
        cost_y1=12.0, cost_sd=3.0,       # ~7 salary + buyout unknown            [J]
    ),
    "Eli Drinkwitz": dict(
        # Missouri 2020-26: 53-34 (2025 8-5, 2026 7-5)                           [R/V]
        p4_w=53, p4_l=34,
        win_2026=7 / 12,                 # 7-5 (4-5 SEC). Only one source        [V?]
        srs_2026=12.2, srs_sd=0.0,       # CFBD /ratings/srs 2026 (12/7)               [V]
        # App State 2018 .846 -> .923, Missouri 2019 .500 -> .609                [R]
        takeovers=[(0.846, 0.923), (0.500, 0.609)],
        # No CFP. Sun Belt title 2019. (2023 Cotton Bowl win not counted)        [R]
        cfp_apps=0, cfp_wins=0, natl_title_games=0, p4_titles=0, g5_titles=1, p4_title_game_losses=0,
        hs_recruiting=6.5, portal=8.0, wat=1.0, subj_sd=1.5,                     # [J]
        # Michigan pays ~11.5 salary (his Mizzou deal averages ~10.75). Buyout was $5M before
        # Dec 1 2026; current amount unknown, assume ~4                         [V/J]
        cost_y1=15.5, cost_sd=3.0,
    ),
    "Will Stein": dict(
        p4_w=8, p4_l=4,                  # first-year head coach, Kentucky 2026  [V]
        win_2026=8 / 12,                 # 8-4 (5-4 SEC), bowl pending           [V]
        srs_2026=10.4, srs_sd=0.0,       # CFBD /ratings/srs 2026 (12/7)               [V]
        takeovers=[(0.417, 0.667)],      # Kentucky 2025 5-7 -> 8-4              [V]
        cfp_apps=0, cfp_wins=0, natl_title_games=0, p4_titles=0, g5_titles=0, p4_title_game_losses=0,
        hs_recruiting=6.0, portal=7.5, wat=1.5, subj_sd=1.5,                     # [J]
        # ~9 salary + buyout of 30% of remaining pay (~$29M left after extension) ~ $8.7M  [V/J]
        cost_y1=17.7, cost_sd=3.0,
    ),
    "Josh Heupel": dict(
        # P4: Tennessee 2021-26 55-22 (UCF 2018-20 = AAC, not counted)          [CFBD]
        p4_w=55, p4_l=22,
        win_2026=10 / 12,                # 10-2 regular season                  [CFBD]
        srs_2026=21.2, srs_sd=0.0,       # CFBD /ratings/srs 2026 (12/7)               [V]
        # UCF 2017 1.000 -> .778, Tennessee 2020 .300 -> .714                    [CFBD]
        takeovers=[(1.000, 0.778), (0.300, 0.714)],
        # CFP: 2024 (0-1), 2026 No. 6 seed vs Iowa Dec 19 (unplayed).
        # AAC title 2018 (UCF 56-41 Memphis). No SEC title-game appearance.      [CFBD/V]
        cfp_apps=2, cfp_wins=0, natl_title_games=0, p4_titles=0, g5_titles=1, p4_title_game_losses=0,
        # Manual-mode scores set from CFBD: classes ~91st pct, portal ~77th pct, WAT +1.6  [J]
        hs_recruiting=8.0, portal=7.5, wat=1.6, subj_sd=1.5,
        # ~11 salary (Tennessee pays ~9) + buyout owed to Tennessee: $8M before 12/15/2025,
        # down $2M a year, so ~$6M now (~$4M after 12/15/2026). Reports differ    [V/J]
        cost_y1=17.0, cost_sd=2.5,
    ),
}

# Probability each coach would take the job if offered.                      [J]
# DeBoer: Alabama AD said Dec 3 that he returns in 2027. $10M buyout. Turned Michigan away in 2025.
# Chesney: signed a 6-year extension at UCLA on Dec 1, 2026.
# Dickert: extended at Wake in Dec 2025. Michigan would be a clear step up.
# Drinkwitz: linked to Michigan in two straight searches, coming off a 7-5 year. Michigan is a step up.
# Stein: extended Dec 1 after his first season. Named on ESPN's list after the Dec 6 firing.
# Heupel: on ESPN's list. Extended through Jan 2030 (Aug 2025), in the CFP, no reported contact
#         or interest. Michigan is a lateral-to-slight step up with a modest buyout.
ATTAINABILITY = {"Kalen DeBoer": 0.25, "Bob Chesney": 0.20, "Jake Dickert": 0.50,
                 "Eli Drinkwitz": 0.40, "Will Stein": 0.30, "Josh Heupel": 0.25}

# --------------------------------------------------------------------------
# 2. METRICS, ANCHORS, WEIGHTS
# anchors = (score-0 value, score-1 value) on a fixed scale meant to span
# realistic P4 head-coach candidates. Values outside the range are clipped.
# --------------------------------------------------------------------------
PRIOR_P, PRIOR_K = 0.50, 20   # shrink P4 win% toward .500 by 20 games' worth

METRICS = {
    #  name               (anchor_lo, anchor_hi, lower_is_better, weight)
    "p4_win_shrunk":      (0.50, 0.80, False, 0.20),
    "win_2026":           (0.50, 1.00, False, 0.08),
    "srs_2026":           (5.0, 25.0,  False, 0.10),
    "program_lift":       (-0.25, 1.0, False, 0.08),
    "postseason_pts":     (0.0, 15.0,  False, 0.12),
    "hs_recruiting":      (3.0, 10.0,  False, 0.10),
    "portal":             (3.0, 10.0,  False, 0.10),
    "wat":                (-4.0, 4.0,  False, 0.14),
    "cost_y1":            (8.0, 30.0,  True,  0.08),
}
WEIGHTS = {k: v[3] for k, v in METRICS.items()}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "weights must sum to 1"

SUBJECTIVE_SD = 1.0   # sd on 0-10 Gemini scores
WAT_SD = 1.2

# Metrics used with --cfbd. Recruiting is split into raw percentile + lift vs the
# program's baseline, portal is a percentile, and WAT is per season.
METRICS_CFBD = {
    "p4_win_shrunk":      (0.50, 0.80, False, 0.20),
    "win_2026":           (0.50, 1.00, False, 0.08),
    "srs_2026":           (5.0, 25.0,  False, 0.10),
    "program_lift":       (-0.25, 1.0, False, 0.08),
    "postseason_pts":     (0.0, 15.0,  False, 0.12),
    "recruit_pct":        (0.30, 1.00, False, 0.06),   # FBS percentile of his classes
    "recruit_lift":       (-30, 30,    False, 0.04),   # 247 pts vs program's prior 3 classes
    "portal_pct":         (0.30, 1.00, False, 0.10),   # FBS percentile, top-15 incoming
    "wat":                (-4.0, 4.0,  False, 0.14),   # wins above talent, per season; ~FBS p5-p95 (sd 2.5, 2022-26)
    "cost_y1":            (8.0, 30.0,  True,  0.08),
}
assert abs(sum(v[3] for v in METRICS_CFBD.values()) - 1.0) < 1e-9


def headroom_lift(before, after):
    """Share of the available room captured: up moves divide by (1-before), down moves by before."""
    d = after - before
    return d / (1 - before) if d >= 0 else d / before


def build_point_estimates():
    rows, sds = {}, {}
    for name, c in CANDIDATES.items():
        g = c["p4_w"] + c["p4_l"]
        p = (c["p4_w"] + PRIOR_P * PRIOR_K) / (g + PRIOR_K)
        pts = (3 * c["cfp_wins"] + 2 * c["cfp_apps"] + 2 * c["natl_title_games"]
               + 2 * c["p4_titles"] + 1 * c["g5_titles"] + 1 * c["p4_title_game_losses"])
        rows[name] = dict(
            p4_win_shrunk=p,
            win_2026=c["win_2026"],
            srs_2026=c["srs_2026"],
            program_lift=np.mean([headroom_lift(b, a) for b, a in c["takeovers"]]),
            postseason_pts=pts,
            hs_recruiting=c["hs_recruiting"],
            portal=c["portal"],
            wat=c["wat"],
            cost_y1=c["cost_y1"],
        )
        sds[name] = dict(
            p4_win_shrunk=np.sqrt(p * (1 - p) / (g + PRIOR_K)),  # binomial noise
            win_2026=0.0, program_lift=0.05, postseason_pts=0.0,
            srs_2026=c["srs_sd"], hs_recruiting=c.get("subj_sd", SUBJECTIVE_SD),
            portal=c.get("subj_sd", SUBJECTIVE_SD), wat=c.get("subj_sd", WAT_SD), cost_y1=c["cost_sd"],
        )
    cols = list(METRICS)
    return pd.DataFrame(rows).T[cols], pd.DataFrame(sds).T[cols]


def build_cfbd_estimates():
    """Same output shape as build_point_estimates, but data-driven metrics come from CFBD.
    Postseason points and cost stay manual (CANDIDATES), since CFBD doesn't cover them."""
    import cfbd_data
    manual, manual_sd = build_point_estimates()
    cf, evidence = cfbd_data.derive(list(CANDIDATES), PRIOR_P, PRIOR_K)

    print("=== CFBD EVIDENCE (audit these) ===")
    for n, lines in evidence.items():
        print(f"\n{n}")
        for line in lines:
            print(f"  - {line}")

    print("\n=== MANUAL vs CFBD, metrics present in both ===")
    for m in ["p4_win_shrunk", "win_2026", "srs_2026", "program_lift"]:
        print(f"  {m:14s} " + "  ".join(
            f"{n.split()[-1]} {manual.loc[n, m]:.3f}->{cf.loc[n, m]:.3f}" for n in CANDIDATES))

    cols = list(METRICS_CFBD)
    raw = pd.DataFrame(index=list(CANDIDATES), columns=cols, dtype=float)
    sd = pd.DataFrame(index=list(CANDIDATES), columns=cols, dtype=float)
    for n in CANDIDATES:
        g = cf.loc[n, "p4_w"] + cf.loc[n, "p4_l"]
        p = cf.loc[n, "p4_win_shrunk"]
        for m in cols:
            raw.loc[n, m] = manual.loc[n, m] if m in ("postseason_pts", "cost_y1") else cf.loc[n, m]
        sd.loc[n] = dict(
            p4_win_shrunk=np.sqrt(p * (1 - p) / (g + PRIOR_K)), win_2026=0.0, srs_2026=0.0,
            program_lift=0.05, postseason_pts=0.0, recruit_pct=0.05, recruit_lift=5.0,
            portal_pct=0.07, wat=0.4, cost_y1=manual_sd.loc[n, "cost_y1"],
        )
    missing = raw.isna()
    if missing.values.any():
        print("\nWARNING: CFBD gave no value for these. Using the midpoint of the range with wide sd:")
        for n, m in zip(*np.where(missing)):
            name, metric = raw.index[n], cols[m]
            lo, hi = METRICS_CFBD[metric][:2]
            raw.loc[name, metric] = (lo + hi) / 2
            sd.loc[name, metric] = (hi - lo) / 4
            print(f"  {name}: {metric}")
    return raw, sd


def normalize(values: np.ndarray, metrics: dict = METRICS) -> np.ndarray:
    """Map raw values (..., n_metrics) onto 0-1 using the fixed anchors."""
    lo = np.array([metrics[m][0] for m in metrics])
    hi = np.array([metrics[m][1] for m in metrics])
    inv = np.array([metrics[m][2] for m in metrics])
    s = np.clip((values - lo) / (hi - lo), 0, 1)
    return np.where(inv, 1 - s, s)


def main():
    use_cfbd = "--cfbd" in sys.argv
    metrics = METRICS_CFBD if use_cfbd else METRICS
    raw, sd = build_cfbd_estimates() if use_cfbd else build_point_estimates()
    raw, sd = raw.astype(float), sd.astype(float)
    names = list(raw.index)
    w = np.array([metrics[m][3] for m in metrics])

    pd.set_option("display.width", 160)
    print(f"\n=== RAW INPUTS ({'CFBD' if use_cfbd else 'manual'}) ===")
    print(raw.round(3).to_string())

    norm = pd.DataFrame(normalize(raw.values, metrics), index=names, columns=list(metrics))
    contrib = norm * w
    base = contrib.sum(axis=1)

    print("\n=== WEIGHTED CONTRIBUTION BY METRIC (points out of 100) ===")
    out = (contrib * 100).round(1)
    out["TOTAL"] = (base * 100).round(1)
    print(out.sort_values("TOTAL", ascending=False).to_string())

    # ---------------- Monte Carlo: input noise x weight disagreement ----------------
    noise = RNG.standard_normal((N_SIM, len(names), len(metrics)))
    sims_raw = raw.values[None] + noise * sd.values[None]
    sims_norm = normalize(sims_raw, metrics)                          # (N, coaches, metrics)

    def run(alpha_vec):
        W = RNG.dirichlet(alpha_vec, size=N_SIM)                      # (N, metrics)
        scores = np.einsum("ncm,nm->nc", sims_norm, W)                # (N, coaches)
        return scores

    scenarios = {
        "Centered on baseline weights (α=30·w)": 30 * w,
        "Loosely centered (α=8·w)": 8 * w,
        "Uniform random weights (Gemini's method)": np.ones(len(metrics)),
    }
    print("\n=== MONTE CARLO: P(ranked #1 on quality), inputs AND weights perturbed, "
          f"{N_SIM:,} sims ===")
    summary = {}
    for label, a in scenarios.items():
        sc = run(a)
        win = pd.Series(np.bincount(sc.argmax(1), minlength=len(names)) / N_SIM, index=names)
        summary[label] = win
        if label.startswith("Centered"):
            centered_scores = sc
    print(pd.DataFrame(summary).map(lambda x: f"{x:.1%}").to_string())

    print("\n=== QUALITY SCORE DISTRIBUTION (centered scenario, 0-100) ===")
    ranks = (-centered_scores).argsort(1).argsort(1) + 1
    dist = pd.DataFrame({
        "p5": np.percentile(centered_scores, 5, axis=0) * 100,
        "median": np.median(centered_scores, axis=0) * 100,
        "p95": np.percentile(centered_scores, 95, axis=0) * 100,
        "mean_rank": ranks.mean(0),
    }, index=names).round(1).sort_values("median", ascending=False)
    print(dist.to_string())

    print("\n=== HEAD-TO-HEAD: P(row scores higher than column) ===")
    h2h = pd.DataFrame(index=names, columns=names, dtype=object)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            h2h.loc[a, b] = "—" if i == j else f"{(centered_scores[:, i] > centered_scores[:, j]).mean():.0%}"
    print(h2h.to_string())

    # ---------------- Attainability layer ----------------
    # Each sim: draw which coaches would say yes. Michigan hires the highest-scoring
    # coach among those who said yes. If nobody says yes, the job goes to someone off this list.
    p_yes = np.array([ATTAINABILITY[n] for n in names])
    yes = RNG.random((N_SIM, len(names))) < p_yes
    masked = np.where(yes, centered_scores, -np.inf)
    any_yes = yes.any(1)
    hired = np.where(any_yes, masked.argmax(1), -1)
    hire_share = pd.Series({n: (hired == i).mean() for i, n in enumerate(names)})
    hire_share["(none of these: off-list hire)"] = (~any_yes).mean()

    print("\n=== REALISTIC OUTCOME: who Michigan ends up hiring (quality × attainability) ===")
    print("Attainability assumptions:", {k: f"{v:.0%}" for k, v in ATTAINABILITY.items()})
    for n, v in hire_share.sort_values(ascending=False).items():
        print(f"  {n:32s} {v:6.1%}")

    ev = (base * pd.Series(ATTAINABILITY)).sort_values(ascending=False)
    print("\nExpected value of pursuing first (baseline quality × P(yes), 0-100):")
    for n, v in ev.items():
        print(f"  {n:15s} {v*100:5.1f}   (quality {base[n]*100:.1f} × {ATTAINABILITY[n]:.0%})")


if __name__ == "__main__":
    main()
