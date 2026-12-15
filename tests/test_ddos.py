import math

import numpy as np

from src.detect import calibrate, cusum_alarms, episodes, evaluate
from src.features import Exact, Sketched
from src.sketches import CountMin, HyperLogLog
from src.traffic import DST_BASE, Day, Event, ticks


def test_count_min_never_underestimates_and_meets_bound():
    rng = np.random.default_rng(0)
    keys = (rng.zipf(1.2, 50_000) % 10**6).astype(np.uint64)
    cm = CountMin(512, 4)
    cm.add(keys)
    u, c = np.unique(keys, return_counts=True)
    err = cm.query(u) - c
    assert err.min() >= 0
    # P(err > e/w * N) <= e^-d per key (Cormode & Muthukrishnan, 2005).
    assert np.mean(err > math.e / 512 * len(keys)) <= math.exp(-4) + 0.01


def test_hyperloglog_relative_error_matches_theory():
    rng = np.random.default_rng(1)
    errs = []
    for trial in range(60):
        h = HyperLogLog(10, seed=trial)
        keys = rng.integers(0, 2**32, 30_000).astype(np.uint64)
        h.add(keys)
        errs.append(h.count() / len(np.unique(keys)) - 1)
    sd = np.std(errs)
    assert abs(np.mean(errs)) < 0.015
    assert sd < 1.3 * 1.04 / math.sqrt(1024)


def test_hll_small_range_and_merge():
    a, b = HyperLogLog(10, seed=3), HyperLogLog(10, seed=3)
    a.add(np.arange(100, dtype=np.uint64))
    b.add(np.arange(50, 150, dtype=np.uint64))
    a.merge(b)
    assert abs(a.count() - 150) < 10


def test_long_alarm_counts_once_per_minute():
    alarm = np.zeros(1000, bool)
    alarm[100:400] = True
    assert len(episodes(alarm)) == 5
    alarm[:] = False
    alarm[[10, 20, 35]] = True  # gaps under 30 s merge
    assert len(episodes(alarm)) == 1


def test_cusum_restarts_after_alarm():
    Z = np.zeros((300, 6))
    Z[50:250, 0] = 5.0  # sustained shift
    a = cusum_alarms(Z, h=20)
    assert a[50:250].sum() > 5  # re-alarms after each restart
    assert not a[:50].any() and not a[260:].any()


def test_calibration_respects_budget():
    rng = np.random.default_rng(0)
    Zs = [rng.normal(size=(3000, 6)) for _ in range(2)]
    h = calibrate(cusum_alarms, Zs, budget=2)
    assert sum(len(episodes(cusum_alarms(z, h))) for z in Zs) <= 2


def test_evaluate_attribution_and_false_alarms():
    ev = [Event("http_flood", 100, 50, 0.1, 7)]
    alarm = np.zeros(400, bool)
    alarm[[110, 300]] = True
    tops = [(DST_BASE + 7, 0)] * 400
    out = evaluate(alarm, ev, tops)
    assert out["attacks"][0]["delay"] == 10 and out["attacks"][0]["attributed"]
    assert out["false_alarms"] == 1


def test_sketch_change_feature_finds_flood_victim():
    day = Day(ticks=900, seed=0, events=[Event("http_flood", 700, 150, 0.1, 1234)])
    ex, sk = Exact(), Sketched(512, 3, 8)
    for t, src, dst, proto in ticks(day):
        fe, fs = ex(src, dst, proto), sk(src, dst, proto)
        if t == 760:
            assert ex.top[0] == DST_BASE + 1234 and sk.top[0] == DST_BASE + 1234
            assert fe[4] > 10 and fs[4] > 10
