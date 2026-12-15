"""Change detection on per-second feature streams.

Each feature is standardised against a slowly moving baseline (EWMA of
mean and variance, frozen while an alarm is raised so an attack does not
become the new normal), then fed to a one-sided CUSUM (Page, 1954):
S_t = max(0, S_{t-1} + z_t - k). The detector alarms when any feature's
S_t exceeds a threshold h. For the share features (SYN, UDP) both
directions are watched.

The ML baseline is an Isolation Forest (Liu et al., 2008) on the same
standardised deviations, trained on benign days.
"""
import numpy as np
from sklearn.ensemble import IsolationForest

from .traffic import DST_BASE


def deviations(F, alpha=0.01, beta=0.05, warmup=600, freeze=4.0, max_frozen=120):
    """z-scores of each feature against a Holt (level + trend) baseline with
    time constant 1 / alpha = 100 s; the trend term removes the lag a plain
    EWMA has while traffic ramps up or down over the day, which would
    otherwise feed CUSUM a steady bias. Returns (Z, frozen share). The baseline is not
    updated on seconds where any |z| >= freeze, so an attack does not
    become the new normal, but after `max_frozen` consecutive frozen
    seconds it updates anyway, so a lasting level shift cannot lock it."""
    T, k = F.shape
    level, trend = F[:warmup].mean(0), np.zeros(k)
    var = F[:warmup].var(0) + 1e-6
    Z = np.zeros((T, k))
    frozen = run = 0
    for t in range(T):
        forecast = level + trend
        d = F[t] - forecast
        Z[t] = d / np.sqrt(var)
        run = run + 1 if np.abs(Z[t]).max() >= freeze else 0
        if run == 0 or run > max_frozen:
            level = forecast + alpha * d
            trend = trend + beta * alpha * d
            var = (1 - alpha) * (var + alpha * d * d)
        else:
            level = forecast  # carry the trend through a frozen stretch
        if run and t >= warmup:
            frozen += 1
    Z[:warmup] = 0
    return Z, frozen / max(T - warmup, 1)


SHARES = (1, 2)  # SYN and UDP share: watched in both directions


def cusum_alarms(Z, h, k=0.5, cols=None):
    """One-sided CUSUMs over the features in `cols`, upward on each and
    downward too on the share features. An alarm fires when any statistic
    crosses h, and all statistics then restart from zero, so a long attack
    cannot leave the detector alarmed into the next event."""
    cols = list(range(Z.shape[1])) if cols is None else list(cols)
    Zc = Z[:, cols]
    down_cols = [cols.index(c) for c in SHARES if c in cols]
    up = np.zeros(len(cols))
    down = np.zeros(len(down_cols))
    alarm = np.zeros(len(Z), dtype=bool)
    for t, z in enumerate(Zc):
        up = np.maximum(0, up + z - k)
        down = np.maximum(0, down - z[down_cols] - k)
        if up.max() > h or (len(down) and down.max() > h):
            alarm[t] = True
            up[:] = 0
            down[:] = 0
    return alarm


def episodes(alarm, merge=30, max_len=60):
    """Alarm episodes: alarming seconds less than `merge` s apart are one
    episode, and an episode longer than `max_len` s counts as one more per
    started minute (an alarm left on is paging someone the whole time, and
    without this an always-on detector would count as one false alarm).
    Returns [(start, end)]."""
    idx = np.flatnonzero(alarm)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(idx) >= merge)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]] + 1
    out = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        out.extend((t, min(t + max_len, e)) for t in range(s, e, max_len))
    return out


def evaluate(alarm, events, tops=None, grace=60):
    """Per attack: delay from its start to the first alarm inside it (None
    if missed). False alarms: episodes that start outside every attack
    window (plus `grace` s after it ends). Flash crowds that start an
    episode are counted separately (they are also false alarms)."""
    attacks = [e for e in events if e.kind != "flash"]
    out = {"attacks": [], "false_alarms": 0, "flash_alarms": 0}
    for e in attacks:
        hit = np.flatnonzero(alarm[e.start: e.start + e.duration])
        rec = {"kind": e.kind, "intensity": e.intensity, "delay": int(hit[0]) if len(hit) else None}
        if tops is not None and len(hit):
            # Attribution: is the top-changing key at the first alarm the victim?
            t = e.start + int(hit[0])
            if e.kind == "carpet":
                rec["attributed"] = bool(tops[t][1] == (DST_BASE >> 8) + e.target)
            else:
                rec["attributed"] = bool(tops[t][0] == DST_BASE + e.target)
        out["attacks"].append(rec)
    for s, _ in episodes(alarm):
        if any(e.start <= s < e.start + e.duration + grace for e in attacks):
            continue
        out["false_alarms"] += 1
        if any(e.start <= s < e.start + e.duration + grace for e in events if e.kind == "flash"):
            out["flash_alarms"] += 1
    return out


def calibrate(alarm_fn, Zs, budget, lo=0.0, hi=1e4, steps=40):
    """Smallest threshold (by bisection) giving at most `budget` alarm
    episodes in total over the benign calibration days."""
    def count(h):
        return sum(len(episodes(alarm_fn(z, h))) for z in Zs)
    if count(hi) > budget:
        return hi
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if count(mid) <= budget else (mid, hi)
    return hi


class Forest:
    def __init__(self, seed=0, cols=None):
        self.model = IsolationForest(n_estimators=200, random_state=seed)
        self.cols = cols

    def _x(self, Z):
        return Z if self.cols is None else Z[:, list(self.cols)]

    def fit(self, Zs):
        self.model.fit(np.concatenate([self._x(z)[600:] for z in Zs]))
        return self

    def score(self, Z):
        s = -self.model.score_samples(self._x(Z))
        # Smooth over the last 5 s (causal), so single noisy seconds do not alarm.
        return np.convolve(s, np.ones(5) / 5)[: len(s)]
