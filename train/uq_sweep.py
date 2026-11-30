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
  reference random draws from the priors flown as an ABC reference set (recover --sweep reads it like a sweep).
  recover   identifiability check: draw hidden "true" parameters, fly fresh episodes at them as if they were observations,
            and recover the parameters from the sweep's samples by rejection ABC on the summary statistics.  Reports
            whether each true value falls inside its 90 % posterior interval and how much the posterior narrows the prior.

  python train/uq_sweep.py screen --scenario cas --pilot both --seeds 512
  python train/uq_sweep.py sweep --scenario bvr --n 64 --seeds 8 --out results/uq_bvr.json
  python train/uq_sweep.py reference --scenario bvr --n 2048 --seeds 16 --out results/uq_bvr_ref.json
  python train/uq_sweep.py recover --sweep results/uq_bvr_ref.json --truths 20 --episodes 128 --stats killchain

Pilots: --pilot scripted (the tactician), neural (the shipped C99 brain, train/checkpoints/final/viper_pilot.bin, flying
every mission including CAS, which the game hands to the tactician) or both (screen only: the same table for each pilot and
the neural-minus-scripted difference of every effect).  --red picks the red jets' pilot the same way.
Blue and red jet parameters are separate (blue_* / red_*), so a change that helps both sides does not cancel itself out.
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
    "blue_jet_pk_mult": (0.5, 1.3),       # kill probability of blue jet-launched missiles (AIM-9X, AIM-120, HARM)
    "red_jet_pk_mult": (0.5, 1.3),        # the same for red jets
    "sam_pk_mult": (0.5, 1.3),            # SAM kill probability
    "blue_radar_range_mult": (0.6, 1.2),  # blue jet radar detection range
    "red_radar_range_mult": (0.6, 1.2),   # red jet radar detection range
    "sam_radar_range_mult": (0.6, 1.2),   # SAM battery search range
    "blue_ir_range_mult": (0.6, 1.2),     # blue IR / visual detection range
    "red_ir_range_mult": (0.6, 1.2),      # red IR / visual detection range
    "datalink_drop": (0.0, 0.6),          # chance per 0.1 s that a jet's tracks are not shared
    "pos_per_km": (0.0, 20.0),            # track position error, m per km of range
    "vel_noise": (0.0, 15.0),             # track velocity error, m/s
    "latency": (0.0, 2.0),                # sensor latency, 0.1 s ticks (rounded)
}
MULTIPLIERS = [k for k in PRIORS if k.endswith("_mult")]                # default 1; everything else defaults to 0
KC_DETECT, KC_LAUNCH, KC_HIT, KC_MISS, KC_KILL = 1, 2, 3, 4, 5
SIDE_BLUE, SIDE_RED, SIDE_SAM = 0, 1, 2
M = {n: i for i, n in enumerate(METRIC_NAMES)}
# outcomes, then kill-chain statistics: per side, how many shots, what fraction hit, how fast the chain runs
OUTPUTS = ("win", "own_lost", "armor_frac", "sam_frac",
           "blue_shots", "blue_hit_rate", "red_shots", "red_hit_rate", "sam_shots", "sam_hit_rate", "sam_defeated_rate",
           "first_detect_s", "first_detect_km", "detect_to_launch_s", "time_of_flight_s")
OUTCOMES = ("win", "own_lost", "armor_frac", "sam_frac")
SCREEN_SHOW = {"cas": ("win", "armor_frac", "blue_shots", "own_lost"),   # bombs log no target, so no CAS timing statistics
               "sead": ("win", "sam_frac", "blue_hit_rate", "sam_shots", "sam_hit_rate", "sam_defeated_rate"),
               "default": ("win", "own_lost", "blue_hit_rate", "red_hit_rate", "first_detect_s", "first_detect_km")}


DUMMY = "(dummy)"


def to_binding(theta, names):
    """parameter rows [n, d] in PRIORS order -> binding rows [n, len(UQ_PARAMS)] (the dummy column is dropped)"""
    out = np.zeros((len(theta), len(ViperVecEnv.UQ_PARAMS)), np.float32)
    for j, name in enumerate(names):
        if name != DUMMY:
            out[:, ViperVecEnv.UQ_PARAMS.index(name)] = theta[:, j]
    return out


def episode_outputs(metrics, events, n):
    """one finished episode -> the OUTPUTS (NaN where undefined, e.g. no shot fired)"""
    ev = events[:n]
    t, kind, actor, subj, side = ev[:, 0], ev[:, 1].astype(int), ev[:, 2].astype(int), ev[:, 3].astype(int), ev[:, 5].astype(int)
    end = (kind == KC_HIT) | (kind == KC_MISS)
    own = actor == 0

    def rate(s):                                                  # hits / finished shots of one side, NaN without a shot
        e = end & (side == s)
        return float((e & (kind == KC_HIT)).sum() / e.sum()) if e.sum() else np.nan

    dsel = own & (kind == KC_DETECT) & (subj < 8)
    det = t[dsel]
    launch = t[own & (kind == KC_LAUNCH)]
    first_det = det.min() if det.size else np.nan
    first_det_km = float(ev[dsel, 6][det.argmin()]) / 1000.0 if det.size else np.nan
    first_launch = launch.min() if launch.size else np.nan
    # time of flight: each of ownship's launches paired with its next hit / miss at the same target
    tofs = []
    ends = [(tt, s) for tt, s in zip(t[own & end], subj[own & end])]
    for tl, sl in zip(t[own & (kind == KC_LAUNCH)], subj[own & (kind == KC_LAUNCH)]):
        nxt = [te for te, se in ends if te >= tl and se == sl]
        if nxt:
            tofs.append(min(nxt) - tl)
    armor_total, sam_total, msl_in = metrics[M["armor_total"]], metrics[M["sam_total"]], metrics[M["msl_in"]]
    return {
        "win": float(metrics[M["success"]]),
        "own_lost": float(metrics[M["survived"]] == 0),
        "armor_frac": float(metrics[M["armor_kills"]] / armor_total) if armor_total > 0 else np.nan,
        "sam_frac": float(metrics[M["sam_kills"]] / sam_total) if sam_total > 0 else np.nan,
        "blue_shots": float(((kind == KC_LAUNCH) & (side == SIDE_BLUE)).sum()),
        "blue_hit_rate": rate(SIDE_BLUE),
        "red_shots": float(((kind == KC_LAUNCH) & (side == SIDE_RED)).sum()),
        "red_hit_rate": rate(SIDE_RED),
        "sam_shots": float(((kind == KC_LAUNCH) & (side == SIDE_SAM)).sum()),
        "sam_hit_rate": rate(SIDE_SAM),
        "sam_defeated_rate": float(metrics[M["msl_defeated"]] / msl_in) if msl_in > 0 else np.nan,
        "first_detect_s": first_det,
        "first_detect_km": first_det_km,
        "detect_to_launch_s": first_launch - first_det if np.isfinite(first_det) and np.isfinite(first_launch) else np.nan,
        "time_of_flight_s": float(np.mean(tofs)) if tofs else np.nan,
    }


def fly(theta, names, scenario, seeds, batch=2048, threads=None, max_steps=4000, pilot="scripted", red="scripted", island=False,
        sep_km=None, sam_doctrine=0, rf=0, jam_w=None):
    """every parameter row flown on its seeds -> outputs [n_rows, n_seeds, n_outputs].
    seeds: [S] shared by every row, or [rows, S] one set per row.  island: over the Isle of Man (exact, curved-Earth line of
    sight); sep_km: (min, max) BVR / WVR start separation."""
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
        neural = pilot == "neural"
        if neural or red == "neural":
            env.use_brain(blue=neural, red=red == "neural")
        if island:
            env.use_island(True)
        if sep_km:
            env.set_separation(1000.0 * sep_km[0], 1000.0 * sep_km[1])
        if sam_doctrine:
            env.set_sam_doctrine(sam_doctrine)
        if rf:
            env.set_rf(rf, jam_blue_w=jam_w[0] if jam_w else 0.0, jam_red_w=jam_w[1] if jam_w else 0.0)
        env.set_uq(params[[r for r, _ in chunk]])
        env.set_episodes(np.array([seeds[r, s] for r, s in chunk], np.uint32), level)
        done = np.zeros(n, bool)
        for _ in range(max_steps):
            env.step(env.brain_actions() if neural else env.teacher_actions())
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


def world(a):
    """the world options of a command: over the island, the start separation and the SAM doctrine"""
    return {"island": bool(a.island), "sep_km": list(a.sep_km) if a.sep_km else None, "sam_doctrine": int(a.sam_doctrine),
            "rf": int(a.rf), "jam_w": list(a.jam_w) if a.jam_w else None}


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
    out = fly(theta, names, a.scenario, seeds, batch=a.batch, threads=a.threads, pilot=a.pilot, red=a.red, **world(a))
    print(f"  flown in {time.time() - t0:.0f} s", flush=True)
    N = a.n
    per = np.nanmean(out, axis=1)                                             # per-sample mean over the seeds [rows, outputs]
    rng = np.random.default_rng(a.seed)
    real = [i for i, nm in enumerate(names) if nm != DUMMY]
    report = {"scenario": a.scenario, "n": N, "seeds": a.seeds, "crn": bool(a.crn), "seed_base": a.seed_base, "priors": PRIORS, "outputs": {},
              "pilot": a.pilot, "red": a.red, **world(a),
              "samples": {"theta": theta[:2 * N][:, real].tolist(), "stats": per[:2 * N].tolist(), "names": [names[i] for i in real],
                          "outputs": list(OUTPUTS)},
              "note": f"blue {a.pilot}, red {a.red}; results describe this simulator under these priors"}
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
    default = np.array([1.0 if k in MULTIPLIERS else 0.0 for k in names])
    rows = [default.copy()]                                                   # the baseline: every parameter at its default
    for nm in names:
        for end in (0, 1):
            row = default.copy()
            row[names.index(nm)] = PRIORS[nm][end]
            rows.append(row)
    seeds = np.array([(a.seed_base + 7919 * k) & 0xFFFFFFFF for k in range(a.seeds)], np.uint32)
    show = SCREEN_SHOW.get(a.scenario, SCREEN_SHOW["default"])
    pilots = ["scripted", "neural"] if a.pilot == "both" else [a.pilot]
    result = {"scenario": a.scenario, "seeds": a.seeds, "red": a.red, "priors": PRIORS, "pilots": {}}
    deltas = {}
    for pilot in pilots:
        t0 = time.time()
        print(f"[uq screen] {a.scenario}, blue {pilot}, red {a.red}: {len(names)} parameters x 2 ends x {a.seeds} shared seeds "
              f"+ baseline = {len(rows) * a.seeds} episodes", flush=True)
        out = fly(np.array(rows), names, a.scenario, seeds, batch=a.batch, threads=a.threads, pilot=pilot, red=a.red, **world(a))
        print(f"  flown in {time.time() - t0:.0f} s\n")
        col = lambda o: out[0][:, OUTPUTS.index(o)]
        base = {o: float(np.nanmean(col(o))) if np.isfinite(col(o)).any() else float("nan") for o in show}
        print(f"{'baseline':22s} {'':16s}  " + "  ".join(f"{base[o]:>9.3f}{'':15s}" for o in show))
        print(f"{'parameter':22s} {'low -> high':>16s}  " + "  ".join(f"{o:>24s}" for o in show))
        res = {"baseline": base, "effects": {}}
        for j, nm in enumerate(names):
            lo_, hi_ = out[1 + 2 * j], out[2 + 2 * j]
            cells, res["effects"][nm] = [], {}
            for o in show:
                k = OUTPUTS.index(o)
                dlt = hi_[:, k] - lo_[:, k]
                dlt = dlt[np.isfinite(dlt)]
                m, se = (dlt.mean(), dlt.std(ddof=1) / np.sqrt(len(dlt))) if len(dlt) > 2 else (np.nan, np.nan)
                sig = "*" if np.isfinite(m) and abs(m) > 1.96 * se else " "
                cells.append(f"{m:+9.3f} +- {1.96 * se:6.3f} {sig}    ")
                res["effects"][nm][o] = {"effect": m, "ci95": 1.96 * se}
                deltas[(pilot, nm, o)] = (m, se)
            print(f"{nm:22s} {PRIORS[nm][0]:7.2f} -> {PRIORS[nm][1]:<6.2f}  " + "  ".join(f"{c:>24s}" for c in cells))
        print("\n* = the high-minus-low difference is outside its 95 % interval around zero (paired over the same seeds).\n")
        result["pilots"][pilot] = res
    if len(pilots) == 2:
        # does a parameter move the neural pilot more than the scripted one?  Both effects are paired differences on the
        # same seeds, but the two pilots fly different fights, so their standard errors add in quadrature.
        print(f"neural minus scripted effect (red {a.red})\n{'parameter':22s} {'':16s}  " + "  ".join(f"{o:>24s}" for o in show))
        result["neural_minus_scripted"] = {}
        for nm in names:
            cells, result["neural_minus_scripted"][nm] = [], {}
            for o in show:
                (mn, sn), (ms, ss) = deltas[("neural", nm, o)], deltas[("scripted", nm, o)]
                d, se = mn - ms, float(np.hypot(sn, ss))
                sig = "*" if np.isfinite(d) and abs(d) > 1.96 * se else " "
                cells.append(f"{d:+9.3f} +- {1.96 * se:6.3f} {sig}    ")
                result["neural_minus_scripted"][nm][o] = {"difference": d, "ci95": 1.96 * se}
            print(f"{nm:22s} {'':16s}  " + "  ".join(f"{c:>24s}" for c in cells))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1, default=float)
        print(f"wrote {a.out}")


def cmd_reference(a):
    """an ABC reference set: plain random draws from the priors, each flown on its own seeds, saved in the sweep's sample
    format (recover --sweep reads either).  A sweep's A and B samples are few (2N); recovery needs thousands."""
    names = list(PRIORS)
    lo, hi = np.array([PRIORS[k][0] for k in names]), np.array([PRIORS[k][1] for k in names])
    theta = lo + np.random.default_rng(a.seed).random((a.n, len(names))) * (hi - lo)
    seeds = ((a.seed_base + 7919 * np.arange(a.n * a.seeds, dtype=np.uint64)) & 0xFFFFFFFF).astype(np.uint32).reshape(a.n, a.seeds)
    t0 = time.time()
    print(f"[uq reference] {a.scenario}, blue {a.pilot}, red {a.red}: {a.n} prior draws x {a.seeds} seeds = {a.n * a.seeds} episodes", flush=True)
    out = fly(theta, names, a.scenario, seeds, batch=a.batch, threads=a.threads, pilot=a.pilot, red=a.red, **world(a))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per = np.nanmean(out, axis=1)
    print(f"  flown in {time.time() - t0:.0f} s")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"scenario": a.scenario, "pilot": a.pilot, "red": a.red, **world(a), "priors": PRIORS, "seeds": a.seeds,
                   "samples": {"theta": theta.tolist(), "stats": per.tolist(), "names": names, "outputs": list(OUTPUTS)}},
                  f, default=float)
    print(f"wrote {a.out}")


def cmd_recover(a):
    with open(a.sweep) as f:
        rep = json.load(f)
    names, outs = rep["samples"]["names"], rep["samples"]["outputs"]
    theta, stats = np.array(rep["samples"]["theta"], float), np.array(rep["samples"]["stats"], float)
    # summary statistics: the outcomes alone (win, losses: the compressed view), or every kill-chain statistic as well
    # (hit rates observe kill probabilities, detection times observe sensor ranges).  A statistic is kept when it is defined
    # in at least 80 % of the samples, with the gaps filled by its mean.
    pool = OUTCOMES if a.stats == "outcome" else outs
    use = [i for i, o in enumerate(outs) if o in pool and np.isfinite(stats[:, i]).mean() >= 0.8 and np.nanstd(stats[:, i]) > 0]
    fill = np.nanmean(stats[:, use], axis=0)
    ref = np.where(np.isfinite(stats[:, use]), stats[:, use], fill)
    sd = ref.std(0) + 1e-9
    lo, hi = np.array([rep["priors"][k][0] for k in names]), np.array([rep["priors"][k][1] for k in names])
    rng = np.random.default_rng(a.seed)
    truths = lo + rng.random((a.truths, len(names))) * (hi - lo)
    seeds = [(a.seed_base + 104729 * k) & 0xFFFFFFFF for k in range(a.episodes)]     # never the sweep's seeds
    print(f"[uq recover] {a.truths} hidden parameter sets x {a.episodes} observed episodes; ABC on {len(use)} summary statistics "
          f"({', '.join(outs[i] for i in use)}), {len(theta)} reference samples, keep the nearest {a.keep:.0%}", flush=True)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                     # all-NaN columns (no shot at all) become the fill
        obs = np.nanmean(fly(truths, names, rep["scenario"], seeds, batch=a.batch, threads=a.threads,
                             pilot=rep.get("pilot", "scripted"), red=rep.get("red", "scripted"),
                             island=rep.get("island", False), sep_km=rep.get("sep_km"),
                             sam_doctrine=rep.get("sam_doctrine", 0), rf=rep.get("rf", 0), jam_w=rep.get("jam_w")), axis=1)[:, use]
    obs = np.where(np.isfinite(obs), obs, fill)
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
                       "statistics": [outs[i] for i in use], "stats": a.stats}, f, indent=1)
        print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--scenario", default="bvr", choices=["bvr", "wvr", "sead", "cas", "mixed"])
    s.add_argument("--pilot", default="scripted", choices=["scripted", "neural"])
    s.add_argument("--n", type=int, default=64, help="Saltelli base samples (a power of two)")
    s.add_argument("--seeds", type=int, default=32, help="episode seeds per parameter sample")
    s.add_argument("--crn", type=int, default=0, help="1: every sample flies the same seeds (see the docstring for why the default is 0)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--seed-base", type=int, default=9100003)
    s.add_argument("--out", default=None)
    c = sub.add_parser("screen")
    c.add_argument("--scenario", default="bvr", choices=["bvr", "wvr", "sead", "cas", "mixed"])
    c.add_argument("--pilot", default="scripted", choices=["scripted", "neural", "both"])
    c.add_argument("--seeds", type=int, default=512)
    c.add_argument("--seed-base", type=int, default=9100003)
    c.add_argument("--out", default=None)
    f = sub.add_parser("reference")
    f.add_argument("--scenario", default="bvr", choices=["bvr", "wvr", "sead", "cas", "mixed"])
    f.add_argument("--pilot", default="scripted", choices=["scripted", "neural"])
    f.add_argument("--n", type=int, default=2048, help="prior draws")
    f.add_argument("--seeds", type=int, default=16, help="episode seeds per draw")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--seed-base", type=int, default=9500011)
    f.add_argument("--out", required=True)
    r = sub.add_parser("recover")
    r.add_argument("--sweep", required=True)
    r.add_argument("--truths", type=int, default=20)
    r.add_argument("--episodes", type=int, default=64)
    r.add_argument("--keep", type=float, default=0.1)
    r.add_argument("--stats", default="killchain", choices=["outcome", "killchain"],
                   help="ABC summary statistics: outcomes only, or outcomes plus kill-chain statistics")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--seed-base", type=int, default=9300007)
    r.add_argument("--out", default=None)
    for p in (s, c, f):
        p.add_argument("--red", default="scripted", choices=["scripted", "neural"], help="who flies the red jets")
        p.add_argument("--island", action="store_true", help="over the Isle of Man (exact, curved-Earth terrain line of sight)")
        p.add_argument("--sep-km", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                       help="BVR / WVR start separation range, km (default: the scenario's own, 8-31 km for BVR)")
        p.add_argument("--sam-doctrine", type=int, default=0, choices=range(16),
                       help="ground-defence bits: 1 keep emitting while guiding and launch only inside the kinematic envelope, "
                            "2 missiles coast and reacquire, 4 another battery can take over guidance, 8 longer-reach interceptor")
        p.add_argument("--rf", type=int, default=0, choices=range(16),
                       help="sensor physics bits: 1 terrain diffraction, 2 radar equation and clutter notch, 4 jamming, 8 cloud")
        p.add_argument("--jam-w", type=float, nargs=2, default=None, metavar=("BLUE", "RED"),
                       help="noise-jammer power of each side's jets, W (needs --rf with bit 4)")
    for p in (s, c, f, r):
        p.add_argument("--batch", type=int, default=2048)
        p.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    {"sweep": cmd_sweep, "screen": cmd_screen, "reference": cmd_reference, "recover": cmd_recover}[a.cmd](a)


if __name__ == "__main__":
    main()
