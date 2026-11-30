"""uq_sweep.py - uncertainty quantification on the C99 simulator: what the outcome distribution is when real-world parameters
are uncertain, and which of those parameters drive it.

  sweep     Saltelli design over the epistemic priors below (scipy Sobol sequence) plus one DUMMY parameter that changes
            nothing: N x (d + 3) parameter samples, each flown on K episode seeds.  Reports, per output: the spread across
            parameter samples (P5 / P50 / P95), how much of the per-episode variance is epistemic (parameters) versus
            aleatoric (dice), and first-order and total Sobol indices with bootstrap 90 % intervals.  A parameter counts as a
            driver only when its total index clearly exceeds the dummy's, which measures the noise floor left by finite K.
            Seeds are independent per sample by default: with shared seeds (--crn 1) any parameter that alters the random
            draws (all the sensor-noise ones) re-rolls the whole fight, and that decorrelation masquerades as a large effect.
            Kill-chain telemetry from the core (detect -> launch -> hit / miss / kill) gives the timing outputs.
  screen    one parameter at a time, low end against high end on the same seeds: the size of each effect with a 95 % interval.
            Cheap, and the right first step: a Sobol sweep only separates effects that are larger than its dice noise.
  recover   identifiability check: draw hidden "true" parameters, fly fresh episodes at them as if they were observations,
            and recover the parameters from the sweep's samples by rejection ABC on the summary statistics.  Reports
            whether each true value falls inside its 90 % posterior interval and how much the posterior narrows the prior.

  python train/uq_sweep.py sweep --scenario bvr --n 64 --seeds 8 --out results/uq_bvr.json
  python train/uq_sweep.py recover --sweep results/uq_bvr.json --truths 20 --episodes 64

Pilots: both sides fly the scripted tactician (the neural pilot needs a GPU or the C99 runtime and is not wired in yet).
The results describe this simulator under these priors; they are not predictions about real systems."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
from viper_puffer import ViperVecEnv, METRIC_NAMES  # noqa: E402
from iface import LEVELS  # noqa: E402

# epistemic priors: name -> (low, high), uniform.  Order of the binding's parameter vector: ViperVecEnv.UQ_PARAMS.
PRIORS = {
    "jet_pk_mult": (0.5, 1.3),        # missile kill probability, jet-launched (AIM-9X, AIM-120, HARM)
    "sam_pk_mult": (0.5, 1.3),        # SAM kill probability
    "radar_range_mult": (0.6, 1.2),   # radar detection range (jets and SAM batteries)
    "ir_range_mult": (0.6, 1.2),      # IR / visual detection range
    "datalink_drop": (0.0, 0.6),      # chance per 0.1 s that a jet's tracks are not shared
    "pos_per_km": (0.0, 20.0),        # track position error, m per km of range
    "vel_noise": (0.0, 15.0),         # track velocity error, m/s
    "latency": (0.0, 2.0),            # sensor latency, 0.1 s ticks (rounded)
}
KC_DETECT, KC_LAUNCH, KC_HIT, KC_MISS, KC_KILL = 1, 2, 3, 4, 5
M = {n: i for i, n in enumerate(METRIC_NAMES)}
OUTPUTS = ("win", "own_lost", "red_shot", "own_shots", "own_hit_rate", "sam_hit_rate", "first_detect_s", "detect_to_launch_s",
           "time_of_flight_s")


DUMMY = "(dummy)"


def to_binding(theta, names):
    """parameter rows [n, d] in PRIORS order -> binding rows [n, 11] (the dummy column is dropped)"""
    out = np.zeros((len(theta), len(ViperVecEnv.UQ_PARAMS)), np.float32)
    for j, name in enumerate(names):
        if name != DUMMY:
            out[:, ViperVecEnv.UQ_PARAMS.index(name)] = theta[:, j]
    return out


def episode_outputs(metrics, events, n):
    """one finished episode -> the OUTPUTS (NaN where undefined, e.g. no shot fired)"""
    ev = events[:n]
    t, kind, actor, subj = ev[:, 0], ev[:, 1].astype(int), ev[:, 2].astype(int), ev[:, 3].astype(int)
    own = actor == 0
    own_end = own & ((kind == KC_HIT) | (kind == KC_MISS))
    sam = actor >= 16
    sam_end = sam & ((kind == KC_HIT) | (kind == KC_MISS)) & (actor < 255)
    det = t[own & (kind == KC_DETECT) & (subj < 8)]
    launch = t[own & (kind == KC_LAUNCH)]
    first_det = det.min() if det.size else np.nan
    first_launch = launch.min() if launch.size else np.nan
    # time of flight: each of ownship's launches paired with its next hit / miss at the same target
    tofs = []
    ends = [(tt, s) for tt, k, s in zip(t[own_end], kind[own_end], subj[own_end])]
    for tl, sl in zip(t[own & (kind == KC_LAUNCH)], subj[own & (kind == KC_LAUNCH)]):
        nxt = [te for te, se in ends if te >= tl and se == sl]
        if nxt:
            tofs.append(min(nxt) - tl)
    hits = int((own & (kind == KC_HIT)).sum())
    return {
        "win": float(metrics[M["success"]]),
        "own_lost": float(metrics[M["survived"]] == 0),
        "red_shot": float(metrics[M["red_shot"]]),
        "own_shots": float(launch.size),
        "own_hit_rate": hits / own_end.sum() if own_end.sum() else np.nan,
        "sam_hit_rate": float((sam_end & (kind == KC_HIT)).sum() / sam_end.sum()) if sam_end.sum() else np.nan,
        "first_detect_s": first_det,
        "detect_to_launch_s": first_launch - first_det if np.isfinite(first_det) and np.isfinite(first_launch) else np.nan,
        "time_of_flight_s": float(np.mean(tofs)) if tofs else np.nan,
    }


def fly(theta, names, scenario, seeds, batch=2048, threads=None, max_steps=4000):
    """every parameter row flown on its seeds -> outputs [n_rows, n_seeds, n_outputs].
    seeds: [S] shared by every row, or [rows, S] one set per row."""
    seeds = np.asarray(seeds, dtype=np.uint32)
    if seeds.ndim == 1:
        seeds = np.broadcast_to(seeds, (len(theta), len(seeds)))
    rows, S = seeds.shape
    jobs = [(r, s) for r in range(rows) for s in range(S)]
    out = np.full((rows, S, len(OUTPUTS)), np.nan)
    params = to_binding(np.asarray(theta, np.float32), names)
    level = LEVELS[scenario]
    for lo in range(0, len(jobs), batch):
        chunk = jobs[lo:lo + batch]
        n = len(chunk)
        env = ViperVecEnv(n, 1, scenario, level, seed=1, num_threads=threads)
        env.set_uq(params[[r for r, _ in chunk]])
        env.set_episodes(np.array([seeds[r, s] for r, s in chunk], np.uint32), level)
        done = np.zeros(n, bool)
        for _ in range(max_steps):
            env.step(env.teacher_actions())
            fin = (env.terminals | env.truncations).astype(bool) & ~done
            if fin.any():                                          # read now: a second episode would overwrite "last episode"
                m = env.metrics(); ev, cnt = env.kill_chain()
                for i in np.nonzero(fin)[0]:
                    r, s = chunk[i]
                    o = episode_outputs(m[i], ev[i], cnt[i])
                    out[r, s] = [o[k] for k in OUTPUTS]
                done |= fin
            if done.all():
                break
        env.close()
    return out


def sobol_indices(fA, fB, fAB, rng, boot=300):
    """Saltelli (2010) first-order and Jansen total-effect estimators, with bootstrap 90 % intervals"""
    def est(idx):
        a, b, ab = fA[idx], fB[idx], fAB[idx]
        var = np.var(np.concatenate([a, b]))
        if var <= 0:
            return np.zeros(ab.shape[1]), np.zeros(ab.shape[1])
        S = np.mean(b[:, None] * (ab - a[:, None]), axis=0) / var
        ST = 0.5 * np.mean((a[:, None] - ab) ** 2, axis=0) / var
        return S, ST
    N = len(fA)
    S, ST = est(np.arange(N))
    bs = [est(rng.integers(0, N, N)) for _ in range(boot)]
    Sb, STb = np.array([b[0] for b in bs]), np.array([b[1] for b in bs])
    return S, ST, np.percentile(Sb, [5, 95], axis=0), np.percentile(STb, [5, 95], axis=0)


def cmd_sweep(a):
    from scipy.stats import qmc
    names = list(PRIORS) + [DUMMY]
    d = len(names)
    lo = np.array([PRIORS[k][0] if k in PRIORS else 0.0 for k in names])
    hi = np.array([PRIORS[k][1] if k in PRIORS else 1.0 for k in names])
    base = qmc.Sobol(2 * d, scramble=True, seed=a.seed).random(a.n)          # N x 2d in [0,1)
    A, B = lo + base[:, :d] * (hi - lo), lo + base[:, d:] * (hi - lo)
    AB = np.repeat(A[None], d, axis=0)                                        # AB[i] = A with column i from B
    for i in range(d):
        AB[i][:, i] = B[:, i]
    theta = np.concatenate([A, B, AB.reshape(-1, d)])                         # N (A) + N (B) + N*d (AB)
    if a.crn:
        seeds = np.array([(a.seed_base + 7919 * k) & 0xFFFFFFFF for k in range(a.seeds)], np.uint32)
    else:
        seeds = ((a.seed_base + 7919 * np.arange(len(theta) * a.seeds, dtype=np.uint64)) & 0xFFFFFFFF).astype(np.uint32).reshape(len(theta), a.seeds)
    t0 = time.time()
    print(f"[uq sweep] {a.scenario}: {len(theta)} parameter samples x {a.seeds} {'shared' if a.crn else 'independent'} seeds = "
          f"{len(theta) * a.seeds} episodes, {d - 1} parameters + a dummy", flush=True)
    out = fly(theta, names, a.scenario, seeds, batch=a.batch, threads=a.threads)
    print(f"  flown in {time.time() - t0:.0f} s", flush=True)
    N = a.n
    per = np.nanmean(out, axis=1)                                             # per-sample mean over the seeds [rows, outputs]
    rng = np.random.default_rng(a.seed)
    real = [i for i, nm in enumerate(names) if nm != DUMMY]
    report = {"scenario": a.scenario, "n": N, "seeds": a.seeds, "crn": bool(a.crn), "seed_base": a.seed_base, "priors": PRIORS, "outputs": {},
              "samples": {"theta": theta[:2 * N][:, real].tolist(), "stats": per[:2 * N].tolist(), "names": [names[i] for i in real],
                          "outputs": list(OUTPUTS)},
              "note": "scripted pilots on both sides; results describe this simulator under these priors"}
    print(f"\n{'output':20s} {'P5':>8s} {'P50':>8s} {'P95':>8s}  epistemic   drivers: total Sobol index above the dummy's noise floor")
    for k, name in enumerate(OUTPUTS):
        y = per[:, k]
        if np.isnan(y[:2 * N]).mean() > 0.2:
            print(f"{name:20s} (undefined in >20% of samples: skipped)")
            continue
        fill = np.nanmean(y)
        yA, yB, yAB = [np.nan_to_num(v, nan=fill) for v in (y[:N], y[N:2 * N], y[2 * N:].reshape(d, N).T)]
        S, ST, Sci, STci = sobol_indices(yA, yB, yAB, rng)
        # variance split on the A and B samples: within-sample (dice) versus between-sample (parameters)
        ep = out[:2 * N, :, k]
        within = np.nanmean(np.nanvar(ep, axis=1, ddof=1))
        between = max(0.0, np.nanvar(np.nanmean(ep, axis=1), ddof=1) - within / a.seeds)
        share = between / (between + within) if between + within > 0 else float("nan")
        q = np.nanpercentile(y[:2 * N], [5, 50, 95])
        dz = names.index(DUMMY)
        floor = STci[1][dz]                                                   # upper 90 % bound of the do-nothing parameter
        drivers = [i for i in np.argsort(-ST) if i != dz and STci[0][i] > floor]
        top = "  ".join(f"{names[i]} {ST[i]:.2f} [{STci[0][i]:.2f},{STci[1][i]:.2f}]" for i in drivers[:4]) or "none above the floor"
        print(f"{name:20s} {q[0]:8.3f} {q[1]:8.3f} {q[2]:8.3f}  {share:9.0%}   floor {floor:.2f} | {top}")
        report["outputs"][name] = {"p5": q[0], "p50": q[1], "p95": q[2], "epistemic_share": share, "noise_floor": floor,
                                   "drivers": [names[i] for i in drivers],
                                   "first_order": dict(zip(names, S.tolist())), "total": dict(zip(names, ST.tolist())),
                                   "first_order_90": {nm: [Sci[0][i], Sci[1][i]] for i, nm in enumerate(names)},
                                   "total_90": {nm: [STci[0][i], STci[1][i]] for i, nm in enumerate(names)}}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1, default=float)
        print(f"\nwrote {a.out}")


def cmd_screen(a):
    """one parameter at a time: its prior's low and high end, everything else at the simulator default, the same seeds for
    both ends (the paired difference cancels most of the dice).  Sizes each effect before a Sobol sweep is worth running."""
    names = list(PRIORS)
    default = {"jet_pk_mult": 1.0, "sam_pk_mult": 1.0, "radar_range_mult": 1.0, "ir_range_mult": 1.0}
    rows = []
    for nm in names:
        for end in (0, 1):
            row = np.array([default.get(k, 0.0) for k in names])
            row[names.index(nm)] = PRIORS[nm][end]
            rows.append(row)
    seeds = np.array([(a.seed_base + 7919 * k) & 0xFFFFFFFF for k in range(a.seeds)], np.uint32)
    t0 = time.time()
    print(f"[uq screen] {a.scenario}: {len(names)} parameters x 2 ends x {a.seeds} shared seeds = {len(rows) * a.seeds} episodes", flush=True)
    out = fly(np.array(rows), names, a.scenario, seeds, batch=a.batch, threads=a.threads)
    print(f"  flown in {time.time() - t0:.0f} s\n")
    show = [o for o in ("win", "own_lost", "own_hit_rate", "detect_to_launch_s", "time_of_flight_s")]
    print(f"{'parameter':18s} {'low -> high':>16s}  " + "  ".join(f"{o:>24s}" for o in show))
    result = {}
    for j, nm in enumerate(names):
        lo_, hi_ = out[2 * j], out[2 * j + 1]
        cells, result[nm] = [], {}
        for o in show:
            k = OUTPUTS.index(o)
            dlt = hi_[:, k] - lo_[:, k]
            dlt = dlt[np.isfinite(dlt)]
            m, se = (dlt.mean(), dlt.std(ddof=1) / np.sqrt(len(dlt))) if len(dlt) > 2 else (np.nan, np.nan)
            sig = "*" if np.isfinite(m) and abs(m) > 1.96 * se else " "
            cells.append(f"{m:+9.3f} +- {1.96 * se:6.3f} {sig}    ")
            result[nm][o] = {"effect": m, "ci95": 1.96 * se}
        print(f"{nm:18s} {PRIORS[nm][0]:7.2f} -> {PRIORS[nm][1]:<6.2f}  " + "  ".join(f"{c:>24s}" for c in cells))
    print("\n* = the high-minus-low difference is outside its 95 % interval around zero (paired over the same seeds).")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"scenario": a.scenario, "seeds": a.seeds, "priors": PRIORS, "effects": result}, f, indent=1, default=float)
        print(f"wrote {a.out}")


def cmd_recover(a):
    with open(a.sweep) as f:
        rep = json.load(f)
    names, outs = rep["samples"]["names"], rep["samples"]["outputs"]
    theta, stats = np.array(rep["samples"]["theta"]), np.array(rep["samples"]["stats"])
    use = [i for i, o in enumerate(outs) if not np.isnan(stats[:, i]).any()]  # summary statistics defined everywhere
    ref = stats[:, use]
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    lo, hi = np.array([rep["priors"][k][0] for k in names]), np.array([rep["priors"][k][1] for k in names])
    rng = np.random.default_rng(a.seed)
    truths = lo + rng.random((a.truths, len(names))) * (hi - lo)
    seeds = [(a.seed_base + 104729 * k) & 0xFFFFFFFF for k in range(a.episodes)]     # never the sweep's seeds
    print(f"[uq recover] {a.truths} hidden parameter sets x {a.episodes} observed episodes; ABC on {len(use)} summary statistics "
          f"({', '.join(outs[i] for i in use)}), {len(theta)} reference samples, keep the nearest {a.keep:.0%}", flush=True)
    obs = np.nanmean(fly(truths, names, rep["scenario"], seeds, batch=a.batch, threads=a.threads), axis=1)[:, use]
    inside = np.zeros((a.truths, len(names)), bool); narrow = np.zeros((a.truths, len(names)))
    k = max(5, int(a.keep * len(theta)))
    for t in range(a.truths):
        dist = np.sqrt((((ref - obs[t]) / sd) ** 2).sum(1))
        post = theta[np.argsort(dist)[:k]]
        q5, q95 = np.percentile(post, [5, 95], axis=0)
        inside[t] = (truths[t] >= q5) & (truths[t] <= q95)
        narrow[t] = 1.0 - (q95 - q5) / (0.9 * (hi - lo))                         # 0 = no narrower than the prior's 90 %
    print(f"\n{'parameter':18s} {'in 90% interval':>16s} {'narrowing':>10s}")
    for j, nm in enumerate(names):
        print(f"{nm:18s} {inside[:, j].mean():15.0%} {narrow[:, j].mean():10.0%}")
    print("\nA calibrated posterior holds the truth about 90% of the time; narrowing near 0 means the summary statistics do not "
          "identify that parameter.")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"truths": truths.tolist(), "inside_90": inside.tolist(), "narrowing": narrow.tolist(), "names": names,
                       "statistics": [outs[i] for i in use]}, f, indent=1)
        print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--scenario", default="bvr", choices=["bvr", "wvr", "sead", "mixed"])
    s.add_argument("--n", type=int, default=64, help="Saltelli base samples (a power of two)")
    s.add_argument("--seeds", type=int, default=32, help="episode seeds per parameter sample")
    s.add_argument("--crn", type=int, default=0, help="1: every sample flies the same seeds (see the docstring for why the default is 0)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--seed-base", type=int, default=9100003)
    s.add_argument("--out", default=None)
    c = sub.add_parser("screen")
    c.add_argument("--scenario", default="bvr", choices=["bvr", "wvr", "sead", "mixed"])
    c.add_argument("--seeds", type=int, default=512)
    c.add_argument("--seed-base", type=int, default=9100003)
    c.add_argument("--out", default=None)
    r = sub.add_parser("recover")
    r.add_argument("--sweep", required=True)
    r.add_argument("--truths", type=int, default=20)
    r.add_argument("--episodes", type=int, default=64)
    r.add_argument("--keep", type=float, default=0.1)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--seed-base", type=int, default=9300007)
    r.add_argument("--out", default=None)
    for p in (s, c, r):
        p.add_argument("--batch", type=int, default=2048)
        p.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    {"sweep": cmd_sweep, "screen": cmd_screen, "recover": cmd_recover}[a.cmd](a)


if __name__ == "__main__":
    main()
