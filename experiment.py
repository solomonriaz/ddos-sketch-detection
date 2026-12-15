"""Detecting DDoS attacks from sampled traffic with kilobytes of state.

    python experiment.py     # writes metrics.json; ~30 min on an M4

Calibration uses two benign days (with flash crowds, no attacks) to set
each detector's threshold to at most one false alarm per four hours.
Test days have attacks of all four types, including the two held-out
types the design never looked at. Every number in the README comes from
metrics.json.
"""
import json
import pickle
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.detect import Forest, calibrate, cusum_alarms, deviations, evaluate
from src.features import AGGREGATE, Exact, Sketched
from src.traffic import HELD_OUT_TYPES, TUNING_TYPES, Day, schedule, ticks

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
CALIBRATION_SEEDS = (100, 101)
TEST_SEEDS = tuple(range(8))
ATTACKS_PER_DAY, FLASH_PER_DAY = 8, 2
SKETCHES = [(32, 2, 4), (128, 2, 6), (512, 3, 8), (2048, 4, 10)]  # (cms width, depth, hll p)
FALSE_ALARMS_PER_DAY = 1


def make_day(seed, test):
    rng = np.random.default_rng(seed + 7)
    kinds = TUNING_TYPES + HELD_OUT_TYPES
    return schedule(Day(seed=seed), kinds, ATTACKS_PER_DAY if test else 0, FLASH_PER_DAY, rng)


def featurise(args):
    """Features per second for one day, cached in data/ (they take minutes
    to compute and do not depend on the detectors)."""
    seed, test = args
    cache = DATA / f"features_{seed}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    out = _featurise(seed, test)
    cache.write_bytes(pickle.dumps(out))
    return out


def _featurise(seed, test):
    day = make_day(seed, test)
    extractors = [Exact()] + [Sketched(w, d, p, seed=seed) for w, d, p in SKETCHES]
    rows = [[] for _ in extractors]
    tops = [[] for _ in extractors]
    for t, src, dst, proto in ticks(day):
        for r, tp, ex in zip(rows, tops, extractors):
            r.append(ex(src, dst, proto))
            tp.append(ex.top)
    return seed, day, [(ex.name, ex.bytes, np.array(r), tp) for ex, r, tp in zip(extractors, rows, tops)]


def summarise(results):
    attacks = [a for r in results for a in r["attacks"]]
    out = {"false_alarms_per_day": float(np.mean([r["false_alarms"] for r in results])),
           "flash_crowds_alarmed": int(sum(r["flash_alarms"] for r in results)),
           "attacks": len(attacks)}
    for kind in TUNING_TYPES + HELD_OUT_TYPES:
        ks = [a for a in attacks if a["kind"] == kind]
        for lo, hi, label in ((0.0, 0.02, "small"), (0.02, 0.1, "medium"), (0.1, 9.0, "large")):
            sel = [a for a in ks if lo <= a["intensity"] < hi]
            det = [a["delay"] for a in sel if a["delay"] is not None]
            out[f"{kind}/{label}"] = {"n": len(sel), "detected": len(det),
                                      "median_delay_s": float(np.median(det)) if det else None}
    det_all = [a["delay"] for a in attacks if a["delay"] is not None]
    attributed = [a["attributed"] for a in attacks if "attributed" in a]
    out["attributed_share_of_detected"] = float(np.mean(attributed)) if attributed else None
    out["detected_share"] = len(det_all) / max(len(attacks), 1)
    out["median_delay_s"] = float(np.median(det_all)) if det_all else None
    return out


def main():
    DATA.mkdir(exist_ok=True)
    jobs = [(s, False) for s in CALIBRATION_SEEDS] + [(s, True) for s in TEST_SEEDS]
    with ProcessPoolExecutor(3) as ex:
        days = {seed: (day, feats) for seed, day, feats in ex.map(featurise, jobs)}
    names = [x[0] for x in days[TEST_SEEDS[0]][1]]
    metrics = {"setup": {"test_days": len(TEST_SEEDS), "hours_per_day": 4, "attacks_per_day": ATTACKS_PER_DAY,
                         "flash_crowds_per_day": FLASH_PER_DAY, "held_out_types": HELD_OUT_TYPES,
                         "false_alarm_budget_per_day": FALSE_ALARMS_PER_DAY,
                         "mean_sampled_packets_per_s": Day().rate},
               "detectors": {}}
    budget = FALSE_ALARMS_PER_DAY * len(CALIBRATION_SEEDS)
    for i, name in enumerate(names):
        nbytes = max(days[s][1][i][1] for s in days)  # exact: the peak second over all days
        cal = [deviations(days[s][1][i][2]) for s in CALIBRATION_SEEDS]
        Zcal = [z for z, _ in cal]
        Ztest = {s: deviations(days[s][1][i][2])[0] for s in TEST_SEEDS}
        tops = {s: days[s][1][i][3] for s in TEST_SEEDS}
        common = {"state_bytes": nbytes, "baseline_frozen_share_calibration": float(np.mean([f for _, f in cal]))}
        variants = [("aggregate only", AGGREGATE), ("all features", None)] if i == 0 else [("all features", None)]
        for label, cols in variants:
            fn = lambda z, h, cols=cols: cusum_alarms(z, h, cols=cols)  # noqa: E731
            h = calibrate(fn, Zcal, budget)
            res = [evaluate(fn(Ztest[s], h), days[s][0].events, tops[s]) for s in TEST_SEEDS]
            key = f"CUSUM, {label}, {name}"
            metrics["detectors"][key] = {**common, "state_bytes": 0 if cols is not None else nbytes,
                                         "threshold": h, **summarise(res)}
            print(key, {k: v for k, v in metrics["detectors"][key].items() if "/" not in k}, flush=True)
            forest = Forest(cols=cols).fit(Zcal)
            fs = lambda z, h, forest=forest: forest.score(z) > h  # noqa: E731
            h = calibrate(fs, Zcal, budget, hi=10.0)
            res = [evaluate(fs(Ztest[s], h), days[s][0].events, tops[s]) for s in TEST_SEEDS]
            metrics["detectors"][f"Isolation Forest, {label}, {name}"] = {
                **common, "state_bytes": 0 if cols is not None else nbytes, "threshold": h, **summarise(res)}
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
