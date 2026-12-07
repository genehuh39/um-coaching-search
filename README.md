# Michigan head-coach candidate model

A scoring model for who should replace Kyle Whittingham at Michigan after the 6-6 2026 season.
It started as a Gemini-generated script (`original_gemini.py`, kept unchanged for comparison).
`coach_model.py` is the rebuilt version: inputs are pulled from data where possible, and
**quality** (how good a coach is) is modeled separately from **attainability** (whether he'd take the job).

Candidates: Kalen DeBoer (Alabama), Josh Heupel (Tennessee), Jake Dickert (Wake Forest),
Bob Chesney (UCLA), Eli Drinkwitz (Missouri), Will Stein (Kentucky).

## Quick start

```bash
pip install -r requirements.txt

python3 coach_model.py --cfbd   # recommended: pulls data from CollegeFootballData.com
python3 coach_model.py          # offline: hand-entered inputs in coach_model.py
python3 original_gemini.py      # the original script, for comparison
```

`--cfbd` needs a free API key from <https://collegefootballdata.com/key>. Save it in
`~/.cfbd_key` (`chmod 600`) or set `CFBD_API_KEY`. A first run makes about 40 calls (the free tier
allows 1,000 a month). Responses are cached in `cfbd_cache/` (gitignored). Current- and next-season
files refresh after 12 hours.

## Results (as of 2026-12-07, `--cfbd`, after the CFP bracket was set)

| Coach | Quality (0-100) | 90% range | P(#1 on quality) | P(Michigan hires him)* |
|---|---|---|---|---|
| **Kalen DeBoer** | **71.1** | 62–79 | **93%** | **24%** |
| Josh Heupel | 60.3 | 52–68 | 5% | 18% |
| Jake Dickert | 52.2 | 42–62 | 1% | 23% |
| Bob Chesney | 47.9 | 36–60 | 0.6% | 6% |
| Eli Drinkwitz | 47.3 | 37–57 | 0.2% | 12% |
| Will Stein | 45.1 | 34–58 | 0.3% | 8% |
| *(someone not on this list)* | | | | 10% |

\* Depends on hand-set probabilities that each coach would say yes (DeBoer 25%, Heupel 25%,
Chesney 20%, Dickert 50%, Drinkwitz 40%, Stein 30%). These are the weakest inputs in the model.

**Reading:** DeBoer is the best candidate under any reasonable weighting (first in 58% of
runs even with fully random weights). Heupel is a clear second: he outscores Dickert in 88% of
runs and Chesney, Drinkwitz and Stein in 93–97%. His case is a strong P4 record (55-22), a
sixth-best 2026 SRS in FBS and top-10%-of-FBS recruiting; his weak spot is program lift, because he took
over an unbeaten UCF team. Dickert stays close to DeBoer on "who Michigan lands" only because of
the higher assumed chance he'd say yes. Practical play: ask DeBoer first, then Heupel, with
Dickert as the most gettable fallback.

## How the model works

1. **Metrics.** Each coach gets ten measurements:

   | Metric | Weight | Range (0 → 1) | Source |
   |---|---|---|---|
   | Power-4 win %, adjusted for sample size | 20% | .50 → .80 | CFBD `/coaches` |
   | Wins above talent (per season) | 14% | −4 → +4 | CFBD `/talent` + `/records` |
   | Postseason points | 12% | 0 → 15 | manual (countable results) |
   | 2026 SRS | 10% | 5 → 25 | CFBD `/ratings/srs` |
   | Transfer portal (FBS percentile) | 10% | .30 → 1.0 | CFBD `/player/portal` |
   | 2026 win % | 8% | .50 → 1.0 | CFBD `/coaches` + `/records` |
   | Program lift | 8% | −.25 → 1.0 | CFBD `/coaches` + `/records` |
   | Year-1 cost to Michigan (lower is better) | 8% | $30M → $8M | manual (reported salary + buyout) |
   | Recruiting rank (FBS percentile) | 6% | .30 → 1.0 | CFBD `/recruiting/teams` |
   | Recruiting gain vs. the program's prior 3 classes | 4% | −30 → +30 pts | CFBD `/recruiting/teams` |

   - **Power-4 win %, adjusted for sample size** = (W + 10) / (G + 20). Short records are pulled toward .500.
   - **Program lift** = at each takeover, the share of the available room captured, averaged across his takeovers.
   - **Postseason points** = 3 per CFP win, 2 per CFP appearance, 2 per national title game, 2 per Power-4 title,
     1 per Group of 5 title, 1 per Power-4 title-game loss.
   - **Wins above talent** = actual wins minus the wins predicted by a fit of FBS win % against the
     247 talent composite, averaged over his last 4 full seasons. The range matches the FBS 5th–95th
     percentile for 2022–26 (standard deviation 2.5 wins).
   - **Recruiting** only credits classes the coach actually signed (class Y+1 for season Y, excluding the class
     after he left). Interim or partial seasons (under 60% of a team's games) are left out.

2. **Scale and weight.** Each value maps onto 0–1 using the fixed ranges above (clipped), then the weighted sum
   gives the quality score. Fixed ranges mean adding or removing a candidate never changes anyone else's score.

3. **Monte Carlo (20,000 runs).** Each run nudges every input by its uncertainty (records have none;
   cost, recruiting, portal and development scores have some) and redraws the weights from a Dirichlet distribution
   centered on the baseline. Three weighting scenarios are reported: close to baseline (α=30·w),
   loose (α=8·w), and fully random (Gemini's original method).

4. **Who gets hired.** In each run, every coach says yes with his assumed probability. Michigan hires
   the highest-scoring coach who said yes, or someone off the list if nobody does.

### Unpublished recruiting classes

When CFBD hasn't ranked a class yet (2027 as of this writing), `cfbd_data.py` rebuilds team points from the
player-level 247 Composite ratings. The method sums each recruit's (rating×100 − 75), weighting the best recruits most
(λ=12), then calibrates the result to the prior year's published points. Against 2026 it matched at r = 0.98,
with a typical error of about 8 points. The run output labels rebuilt classes, and official numbers replace
them once CFBD publishes.

## What changed from the Gemini script

| Gemini script | Problem | This version |
|---|---|---|
| Min-max scaling over 3 coaches | Best and worst always get 1 and 0, so tiny gaps (SRS 18.43 vs 18.11) swing the result | Fixed ranges |
| Career FBS win % | Ignores level of competition and sample size | Power-4 win %, adjusted for sample size |
| One-season turnaround | Penalizes coaches who inherit good teams; DeBoer's was also wrong | Program lift across all takeovers |
| Subjective 0–10 pedigree, recruiting, portal, development | Unsourced. Several were badly wrong (DeBoer development −0.8 vs CFBD +2.2; Dickert portal 9.2/10 vs CFBD 45th percentile) | Countable postseason points; CFBD-derived metrics |
| Five overlapping winning metrics, 65% of the weight | Counts winning several times | Fewer, separate metrics |
| Monte Carlo varied only the weights, uniformly | Ignores input uncertainty; cost can count as much as winning | Inputs varied too; weights centered on baseline |
| No availability | A great coach who won't come scores the same as one who will | Separate attainability step |
| Minor bugs | A coach with zero simulated wins vanished from the output; weights not checked | Fixed |

## Known limitations

- **Attainability and cost are judgment calls.** Some buyout terms (Dickert's; Chesney's and Stein's
  after their December 2026 extensions) aren't public. Reports of Heupel's buyout differ; the model
  assumes about $6M (it drops by $2M on December 15).
- **Chesney is underrated.** His recruiting and portal percentiles come mostly from his James Madison years
  in the Sun Belt. Counting only his UCLA data would lift him to roughly 56–57.
- **The portal metric measures haul quality, not usage.** It doesn't track how many transfers became starters.
- **Postseason points are entered by hand.** They reflect the bracket set on 2026-12-06: Tennessee
  (No. 6 seed) and Wake Forest (No. 4, bye) get CFP-appearance credit, but no CFP games have been played yet.
- **2027 commitments can still flip** before February signing day.
- **Input errors are treated as unrelated**, which slightly overstates how certain the ranking is.
- **Not covered:** Michigan ties, compliance history and scheme fit.
- **On3 rankings aren't used.** On3 blocks automated access. The 247 Composite (through CFBD) is used instead.

## Files

| File | Purpose |
|---|---|
| `coach_model.py` | Model: inputs, metrics, Monte Carlo, hiring step. `--cfbd` switches the data source |
| `cfbd_data.py` | CFBD API client, cache, and metric calculations; prints the evidence behind each number |
| `original_gemini.py` | The original Gemini script, unchanged |
