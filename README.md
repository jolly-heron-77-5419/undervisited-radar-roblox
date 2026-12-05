# Undervisited Radar — Roblox Breakout Forecaster

Ranks the Roblox games under 25,000 visits in a snapshot most likely to pass
100,000 visits within the next 30 days. Built for make.fun's
"Undervisited Radar: Rank the Next Roblox Breakout" bounty ($500).

## How it works

`main.ts` (Node 22, no dependencies, no network) reads the single `*.in`
snapshot from `/input` (or `MAKEFUN_INPUT_DIR`) and writes
`{"ranked": [...]}` to `/output/<id>.out` (or `MAKEFUN_OUTPUT_DIR`).

The ranking is an ensemble of two models fitted on the 12 public practice
snapshots (68 breakouts among 2,325 eligible games):

1. **Logistic regressions for P(breakout)** — one for established games
   (≥ 4 days of nonzero history), one for new launches (≤ 3 days). Features:
   recent daily level vs the rate needed to reach 100k in 30 days, log-linear
   growth slopes (14-day and recent 5-day, penalising an extreme recent
   slope), growth age (days since daily visits first doubled — sustained
   growers crossed long ago, one-day spikes only on the spike day),
   last-day / 7-day-max decay, spike size, favorites share and session
   length as staying-power signals.
2. **Log-multiplier regression** — predicts log(future 30-day daily visits /
   recent daily level) from the same features and scores a game by
   log(projected total / 100,000). New launches score by last-day level vs
   needed rate.

The two models combine by percentile rank: 50/50 in quiet weeks (where the
games nearest the 100k threshold are the ones that make it) and 80%
logistic / 20% multiplier in normal and viral weeks (where growth dynamics
dominate).

**Week-kind gating.** The platform drift — median log growth of the
established (ineligible) games, last 7 days vs first 7 days — reveals the
week kind. Practice drifts: no-breakout weeks −0.146…−0.178, quiet
−0.029…−0.085, normal −0.002…+0.026, viral +0.186…+0.220. When the drift is
below −0.115 (a no-breakout week) the answer is the empty list; quiet weeks
take the top 2, normal weeks the top 6, viral weeks the full 10.

Deterministic: fixed weights, id tie-breaks, no randomness or clock use.
Runs in ~0.2 s per snapshot (cap 2 s).

## Practice results (kit checker, bar 0.4; ex1 bar 1.0)

| case | kind | score | | case | kind | score |
|------|------|-------|-|------|------|-------|
| ex1  | —    | 1.000 | | p07  | viral | 0.555 |
| p01  | quiet | 0.613 | | p08  | viral | 0.934 |
| p02  | quiet | 0.613 | | p09  | viral | 0.794 |
| p03  | quiet | 0.765 | | p10  | none  | 1.000 |
| p04  | normal | 0.624 | | p11  | none  | 1.000 |
| p05  | normal | 0.494 | | p12  | none  | 1.000 |
| p06  | normal | 0.417 | | | | |

13/13 pass — 100/100 dev points. Leave-one-case-out cross-validation of
the same design (refit on 11 cases, tested on the 12th): 12/12 practice
cases pass at 0.4.

## Run

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
```
