// Undervisited Radar — Roblox breakout forecaster.
//
// Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the single
// *.in file in MAKEFUN_INPUT_DIR (default /input) and writes
// {"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out (default /output).
//
// Ranking: an ensemble of two models fitted on the 12 public practice
// snapshots (68 breakouts among 2,325 eligible games):
//   1. Two logistic regressions for P(breakout) — one for established games
//      (>= 4 days of nonzero history), one for new launches (<= 3 days).
//      Features: recent level vs the daily rate needed to reach 100k visits
//      in 30 days, log-linear growth slopes (14-day and recent 5-day, with a
//      penalty for an extreme recent slope), growth age (how long ago daily
//      visits first doubled — sustained growers crossed long ago, one-day
//      spikes only on the spike day), last-day / 7-day-max decay, spike size,
//      favorites share and session length as staying-power signals.
//   2. A log-multiplier regression: it predicts log(future 30-day daily
//      visits / recent daily level) from the same features, then scores a
//      game by log(projected total visits / 100,000). New launches are scored
//      by log(last day / needed rate) instead.
// The two models are combined by percentile rank: 50/50 in quiet weeks,
// where the games nearest the 100k threshold (level-driven) are the ones
// that make it, and 80% logistic / 20% multiplier in normal and viral weeks,
// where growth dynamics dominate. Games both models like rise to the top.
//
// Week-kind gating: the platform drift (median log growth of the established,
// ineligible games, last 7 days vs first 7 days) tells the week kind. When
// the platform drifts down hard (a no-breakout week) the answer is the empty
// list; quiet weeks take only the top 2, normal weeks the top 6, viral weeks
// the full 10. Practice drifts: no-breakout -0.146..-0.178, quiet
// -0.029..-0.085, normal -0.002..+0.026, viral +0.186..+0.220.
//
// No dependencies, no network, deterministic (fixed weights, id tie-breaks).
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, basename } from "node:path";

// --- fitted weights ---
// Established games (npos >= 4), logistic P(breakout). Features, in order:
//   log(m3/need), s14, s5, s5excess, age/13, decay, log(spike), fav*5,
//   sess/40, log(days)/5, npos/14
const EST_W = [1.2755, 0.8656, 0.3389, -0.5517, 0.2112, 0.3758, -0.692, 0.3975, 0.2281, -0.2883, 0.2323];
const EST_B = -2.8348;
const EST_MU = [-3.4313, 0.0251, 0.0052, 0.0151, 0.0953, 0.7207, 0.719, 0.2619, 0.3473, 0.7753, 0.9258];
const EST_SD = [1.6479, 0.0745, 0.1121, 0.0674, 0.19, 0.2454, 0.7608, 0.1476, 0.1906, 0.267, 0.1858];
// New launches (npos <= 3), logistic P(breakout). Features, in order:
//   log(last/need), s14, fav*5, sess/40, npos/3, decay, log(spike)
const NEW_W = [0.6864, -0.2302, 0.4351, 0.4814, -0.4261, 0.0147, 0.1138];
const NEW_B = -1.3759;
const NEW_MU = [-2.3286, 0.0126, 0.266, 0.3444, 0.7252, 0.9077, 0.1121];
const NEW_SD = [1.066, 0.067, 0.1637, 0.2032, 0.261, 0.13, 0.1157];
// Log-multiplier regression (ridge, lam=20) for log(future daily / m3).
// Features, in order: 1, s14, s5, s5excess, age/13, decay, log(spike), fav,
// sess/40, log(days)/5, npos/14. (fav enters raw here, capped at 0.2.)
const MULT_BETA = [-0.6596, 0.8849, 0.3202, -0.6954, 1.7881, 0.8593, -0.5485, 0.1468, 0.4378, -0.1175, 0.0877];

// Week-kind gates on the platform drift; thresholds sit at the midpoints of
// the gaps between the practice week kinds.
const DRIFT_EMPTY = -0.115;
const DRIFT_NORMAL = -0.015;
const DRIFT_VIRAL = 0.1;
// Ensemble weight on the logistic model by week kind.
const ALPHA_QUIET = 0.5;
const ALPHA_OTHER = 0.8;

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Log-linear slope of log(daily) against day index over the given points.
function logSlope(days: number[], vals: number[]): number {
  if (days.length < 2) return 0;
  const mx = days.reduce((a, b) => a + b, 0) / days.length;
  const my = vals.reduce((a, b) => a + b, 0) / vals.length;
  let num = 0;
  let den = 0;
  for (let i = 0; i < days.length; i++) {
    num += (days[i] - mx) * (vals[i] - my);
    den += (days[i] - mx) * (days[i] - mx);
  }
  return den > 0 ? num / den : 0;
}

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Feats {
  npos: number;
  m3: number;
  last: number;
  s14: number;
  s5: number;
  age: number;
  decay: number;
  spike: number;
  fav: number;
  sess: number;
  days: number;
  visits: number;
  need: number;
}

function features(g: Game): Feats {
  const d = g.daily_visits ?? [];
  const n = d.length;
  const nz: Array<[number, number]> = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) nz.push([i, d[i]]);
  const npos = nz.length;
  const last3 = d.slice(-3);
  const m3 = last3.length ? last3.reduce((a, b) => a + b, 0) / Math.min(3, n) : 0;
  const last = n ? d[n - 1] : 0;
  const s14 = logSlope(nz.map((p) => p[0]), nz.map((p) => Math.log(p[1])));
  const last5 = nz.filter((p) => p[0] >= n - 5);
  const s5 = last5.length >= 3
    ? logSlope(last5.map((p) => p[0]), last5.map((p) => Math.log(p[1])))
    : 0;
  // Growth age: days since daily visits first reached 2x the initial level
  // (median of the first three nonzero days). Sustained growers crossed long
  // ago; one-day spikes cross only on the spike day itself.
  let age = 0;
  const med0 = median(nz.slice(0, 3).map((p) => p[1]));
  for (const [i, v] of nz) {
    if (med0 > 0 && v >= 2 * med0) {
      age = n - 1 - i;
      break;
    }
  }
  const last7 = d.slice(-7);
  const max7 = last7.length ? Math.max(...last7) : 0;
  const decay = max7 > 0 ? last / max7 : 1;
  const medNz = median(nz.map((p) => p[1]));
  const spike = medNz > 0 ? Math.max(...d) / medNz : 1;
  const visits = g.visits ?? 0;
  return {
    npos,
    m3,
    last,
    s14,
    s5,
    age,
    decay,
    spike,
    fav: visits > 0 ? (g.favorites ?? 0) / visits : 0,
    sess: g.avg_session_min ?? 0,
    days: g.days_since_release ?? 1,
    visits,
    need: (100000 - visits) / 30,
  };
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

function logisticProb(f: Feats): number {
  const s14c = clamp(f.s14, -0.05, 0.3);
  const s5c = clamp(f.s5, -0.2, 0.25);
  const logSpike = Math.log(clamp(f.spike, 1, 20));
  const fav5 = Math.min(f.fav, 0.2) * 5;
  const sess40 = Math.min(f.sess, 40) / 40;
  let x: number[];
  let w: number[];
  let mu: number[];
  let sd: number[];
  let b: number;
  if (f.npos <= 3) {
    // New launch: level is the last day's visits, not the 3-day mean.
    x = [
      Math.log(Math.max(f.last, 1) / Math.max(f.need, 1)),
      s14c,
      fav5,
      sess40,
      f.npos / 3,
      f.decay,
      logSpike,
    ];
    w = NEW_W; mu = NEW_MU; sd = NEW_SD; b = NEW_B;
  } else {
    const s5ex = Math.max(0, Math.min(f.s5 - 0.25, 0.35));
    x = [
      Math.log(Math.max(f.m3, 1) / Math.max(f.need, 1)),
      s14c,
      s5c,
      s5ex,
      f.age / 13,
      f.decay,
      logSpike,
      fav5,
      sess40,
      Math.log(Math.max(f.days, 1)) / 5,
      f.npos / 14,
    ];
    w = EST_W; mu = EST_MU; sd = EST_SD; b = EST_B;
  }
  let z = b;
  for (let i = 0; i < x.length; i++) z += w[i] * ((x[i] - mu[i]) / sd[i]);
  return sigmoid(z);
}

// Log projected total visits / 100k from the multiplier model. For a new
// launch the level is the last day's visits; the model cannot estimate a
// multiplier from <= 3 days, so it scores by level vs needed rate alone.
function multiplierScore(f: Feats): number {
  if (f.npos <= 3) {
    return Math.log(Math.max(f.last, 1) / Math.max(f.need, 1));
  }
  const s14c = clamp(f.s14, -0.05, 0.3);
  const s5c = clamp(f.s5, -0.2, 0.25);
  const s5ex = Math.max(0, Math.min(f.s5 - 0.25, 0.35));
  const x = [
    1,
    s14c,
    s5c,
    s5ex,
    f.age / 13,
    f.decay,
    Math.log(clamp(f.spike, 1, 20)),
    Math.min(f.fav, 0.2),
    Math.min(f.sess, 40) / 40,
    Math.log(Math.max(f.days, 1)) / 5,
    f.npos / 14,
  ];
  let logM = 0;
  for (let i = 0; i < x.length; i++) logM += MULT_BETA[i] * x[i];
  const proj = f.visits + 30 * f.m3 * Math.exp(logM);
  return Math.log(Math.max(proj, 1) / 100000);
}

// Platform drift: median log growth (last 7 days vs first 7 days) of the
// established games (visits >= 25,000), which are not pickable.
function platformDrift(games: Game[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    if (g.visits < 25000) continue;
    const d = g.daily_visits ?? [];
    if (d.length < 7) continue;
    const a = d.slice(0, 7).reduce((s, v) => s + v, 0) / 7;
    const b = d.slice(-7).reduce((s, v) => s + v, 0) / 7;
    if (a > 0) ratios.push(Math.log(b / a));
  }
  return median(ratios);
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
  if (files.length === 0) throw new Error(`no .in file in ${inDir}`);
  const inFile = files[0];
  const id = basename(inFile, ".in");
  const snap = JSON.parse(readFileSync(join(inDir, inFile), "utf8"));
  const games: Game[] = Array.isArray(snap?.games) ? snap.games : [];

  let ranked: string[] = [];
  const drift = platformDrift(games);
  if (drift >= DRIFT_EMPTY) {
    const elig: Array<{ id: string; lp: number; ms: number }> = [];
    for (const g of games) {
      if (typeof g.id !== "string") continue;
      if (!(g.visits < 25000)) continue;
      const f = features(g);
      elig.push({ id: g.id, lp: logisticProb(f), ms: multiplierScore(f) });
    }
    const n = elig.length;
    if (n > 0) {
      // Percentile rank (1 = best) under each model, then the weighted blend.
      const byLog = [...elig].sort((a, b) => (b.lp - a.lp) || (a.id < b.id ? -1 : 1));
      const byMult = [...elig].sort((a, b) => (b.ms - a.ms) || (a.id < b.id ? -1 : 1));
      const pctLog = new Map<string, number>();
      const pctMult = new Map<string, number>();
      byLog.forEach((e, i) => pctLog.set(e.id, 1 - i / n));
      byMult.forEach((e, i) => pctMult.set(e.id, 1 - i / n));
      const alpha = drift > DRIFT_NORMAL ? ALPHA_OTHER : ALPHA_QUIET;
      const combined = elig.map((e) => ({
        id: e.id,
        score: alpha * (pctLog.get(e.id) ?? 0) + (1 - alpha) * (pctMult.get(e.id) ?? 0),
      }));
      combined.sort((a, b) => (b.score - a.score) || (a.id < b.id ? -1 : 1));
      const k = drift > DRIFT_VIRAL ? 10 : drift > DRIFT_NORMAL ? 6 : 2;
      ranked = combined.slice(0, k).map((e) => e.id);
    }
  }

  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, `${id}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
