"""Sampled edge traffic with flash crowds and DDoS attacks.

Edge networks detect attacks from *sampled* packets (e.g. 1 in 1,000),
aggregated per second. This simulates those samples directly: each tick
is one second, and each sampled packet has a source address, a
destination address and a protocol (TCP SYN, other TCP, UDP).

Benign traffic: Zipf-popular destinations (4,096 addresses in 16 /24s),
Zipf-popular sources from a population of 300,000, a diurnal rate with
slow random drift, and Poisson noise.

Flash crowds are legitimate surges: one destination gets 3-10x its normal
traffic from many new sources, with more connection set-ups (SYN share
rises to ~12%). A good detector should *not* alarm on them; they are
counted as false alarms.

Attacks, each against one destination or prefix:
- udp_flood: a fixed botnet of 5,000 hosts sends UDP to one address.
- syn_flood: spoofed random sources send TCP SYN to one address.
- http_flood: the botnet sends ordinary TCP to one address, so the
  protocol mix barely moves; only per-destination counts reveal it.
- carpet: a botnet spreads UDP evenly over all 256 addresses of a /24,
  so no single address looks unusual (held out from tuning).
- pulse: a UDP flood that is on for 10 s and off for 50 s (held out).
"""
from dataclasses import dataclass, field

import numpy as np

SYN, TCP, UDP = 0, 1, 2
N_DST = 4096
PREFIXES = 16
DST_BASE = 0x0A000000  # 10.0.0.0, customer space
TUNING_TYPES = ("udp_flood", "syn_flood", "http_flood")
HELD_OUT_TYPES = ("carpet", "pulse")


@dataclass
class Event:
    kind: str
    start: int
    duration: int
    intensity: float  # attack packets / mean benign packets per tick
    target: int  # destination index, or prefix index for carpet

    def active(self, t):
        if not self.start <= t < self.start + self.duration:
            return False
        return self.kind != "pulse" or (t - self.start) % 60 < 10


@dataclass
class Day:
    ticks: int = 14_400  # four hours of seconds
    rate: float = 2_000.0  # mean sampled benign packets per second
    seed: int = 0
    events: list = field(default_factory=list)


def schedule(day: Day, kinds, n_attacks, n_flash, rng):
    """Random non-overlapping events, with a quiet first 30 minutes so the
    detectors' baselines can settle."""
    events, t = [], 1800
    slots = n_attacks + n_flash
    gap = (day.ticks - 1800) // max(slots, 1)
    order = rng.permutation(["attack"] * n_attacks + ["flash"] * n_flash)
    for i, what in enumerate(order):
        dur = int(rng.integers(120, 400))
        # Each event sits in its own slot with at least 300 s of quiet after it.
        start = 1800 + i * gap + int(rng.integers(0, gap - dur - 300))
        if what == "flash":
            events.append(Event("flash", start, dur, float(rng.uniform(3, 10)), int(rng.integers(0, 64))))
        else:
            kind = str(rng.choice(kinds))
            intensity = float(np.exp(rng.uniform(np.log(0.005), np.log(0.5))))
            target = int(rng.integers(0, PREFIXES)) if kind == "carpet" else int(rng.integers(0, N_DST))
            events.append(Event(kind, start, dur, intensity, target))
    day.events = events
    return day


def ticks(day: Day):
    """Yields (t, src uint64[], dst uint64[], proto int8[]) per second."""
    rng = np.random.default_rng(day.seed)
    pop = 300_000
    src_w = rng.permutation(np.arange(1, pop + 1) ** -1.1)
    src_w /= src_w.sum()
    src_ids = rng.integers(1, 2**32, pop).astype(np.uint64)
    dst_w = np.arange(1, N_DST + 1) ** -1.0
    dst_w = rng.permutation(dst_w / dst_w.sum())
    botnet = rng.integers(1, 2**32, 5000).astype(np.uint64)
    drift = 0.0
    for t in range(day.ticks):
        drift = 0.999 * drift + 0.003 * rng.normal()  # slow wander, sd about 0.07 in log rate
        lam = day.rate * (1 + 0.35 * np.sin(2 * np.pi * t / day.ticks - np.pi / 2)) * np.exp(drift)
        n = rng.poisson(lam)
        src = src_ids[rng.choice(pop, n, p=src_w)]
        dst = rng.choice(N_DST, n, p=dst_w).astype(np.uint64)
        u = rng.random(n)
        proto = np.where(u < 0.04 * 0.8, SYN, np.where(u < 0.8, TCP, UDP)).astype(np.int8)
        parts = [(src, dst, proto)]
        for e in day.events:
            if not e.active(t):
                continue
            if e.kind == "flash":
                k = rng.poisson(lam * dst_w[e.target] * (e.intensity - 1))
                s = rng.integers(1, 2**32, k).astype(np.uint64)  # many new real users
                p = np.where(rng.random(k) < 0.12, SYN, TCP).astype(np.int8)
                parts.append((s, np.full(k, e.target, np.uint64), p))
                continue
            k = rng.poisson(e.intensity * day.rate)
            if e.kind in ("udp_flood", "pulse"):
                parts.append((botnet[rng.integers(0, 5000, k)], np.full(k, e.target, np.uint64), np.full(k, UDP, np.int8)))
            elif e.kind == "http_flood":
                parts.append((botnet[rng.integers(0, 5000, k)], np.full(k, e.target, np.uint64), np.full(k, TCP, np.int8)))
            elif e.kind == "syn_flood":
                parts.append((rng.integers(1, 2**32, k).astype(np.uint64), np.full(k, e.target, np.uint64), np.full(k, SYN, np.int8)))
            elif e.kind == "carpet":
                d = (e.target * 256 + rng.integers(0, 256, k)).astype(np.uint64)
                parts.append((botnet[rng.integers(0, 5000, k)], d, np.full(k, UDP, np.int8)))
        src = np.concatenate([p[0] for p in parts])
        dst = np.concatenate([p[1] for p in parts]) + np.uint64(DST_BASE)
        proto = np.concatenate([p[2] for p in parts])
        yield t, src, dst, proto
