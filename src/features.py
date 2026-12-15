"""Per-second features, from exact counting or from sketches.

Aggregate features (no per-key state):
1. log packets   2. SYN share   3. UDP share   4. log distinct sources

Per-key change features (Krishnamurthy et al., IMC 2003, "sketch-based
change detection"): each destination address and each /24 keeps a
slowly decayed baseline rate (EWMA, time constant 300 s). Each second,
for every key seen,
    z = (count - baseline) / sqrt(baseline + 1)     (a Poisson z-score)
5. max z over destination addresses   6. max z over /24 prefixes
The key with the largest z is the detector's guess at the victim.

`Exact` keeps a count and a baseline per key. `Sketched` keeps two
Count-Min tables per key type with the same hashes: this second's counts
and the decayed baseline (both linear, so the EWMA can be applied to the
whole table), and a HyperLogLog for distinct sources. Its state is fixed
whatever the traffic.
"""
import numpy as np

from .sketches import CountMin, HyperLogLog
from .traffic import DST_BASE, N_DST, SYN, UDP

NAMES = ("packets", "syn_share", "udp_share", "distinct_src", "dst_change", "prefix_change")
AGGREGATE = (0, 1, 2, 3)
DECAY = 1 / 300


def _z(now, base):
    return (now - base) / np.sqrt(base + 1)


class Exact:
    """Exact state: a baseline per destination and per /24 seen so far
    (4-byte key + 4-byte float at 50% hash-table load: 16 bytes each), plus
    this second's distinct sources (8 bytes each). `peak_bytes` is the
    largest second. (Destinations are stored in arrays indexed by address
    offset for speed; the byte count is what a hash table would need.)"""
    name = "exact"

    def __init__(self):
        self.base = [np.zeros(N_DST), np.zeros(N_DST // 256)]
        self.seen = [np.zeros(N_DST, bool), np.zeros(N_DST // 256, bool)]
        self.peak_bytes = 0
        self.top = (None, None)

    def _change(self, idx, i):
        c = np.bincount(idx, minlength=len(self.base[i])).astype(float)
        u = np.flatnonzero(c)
        z = _z(c[u], self.base[i][u])
        self.base[i] = self.base[i] * (1 - DECAY) + DECAY * c
        self.seen[i][u] = True
        j = int(np.argmax(z))
        return float(z[j]), int(u[j])

    def __call__(self, src, dst, proto):
        n = max(len(src), 1)
        n_src = len(np.unique(src))
        off = (dst - np.uint64(DST_BASE)).astype(np.int64)
        zd, kd = self._change(off, 0)
        zp, kp = self._change(off >> 8, 1)
        self.top = (kd + DST_BASE, kp + (DST_BASE >> 8))
        self.peak_bytes = max(self.peak_bytes, 16 * (self.seen[0].sum() + self.seen[1].sum()) + 8 * n_src)
        return np.array([np.log1p(len(src)), (proto == SYN).sum() / n, (proto == UDP).sum() / n,
                         np.log1p(n_src), zd, zp])

    @property
    def bytes(self):
        return int(self.peak_bytes)


class Sketched:
    def __init__(self, width, depth, hll_p, seed=0):
        self.now = [CountMin(width, depth, seed), CountMin(width, depth, seed + 1)]
        self.base = [CountMin(width, depth, seed), CountMin(width, depth, seed + 1)]  # same hashes
        for b in self.base:
            b.table = b.table.astype(np.float64)
        self.hll = HyperLogLog(hll_p, seed)
        self.name = f"cms {width}x{depth}, hll 2^{hll_p}"
        self.top = (None, None)

    @property
    def bytes(self):
        # Two count tables (32-bit) and two baseline tables (32-bit float) + HLL.
        return sum(c.bytes for c in self.now) * 2 + self.hll.bytes

    def _change(self, keys, i):
        now, base = self.now[i], self.base[i]
        now.reset()
        now.add(keys)
        u = np.unique(keys)
        z = _z(now.query(u).astype(float), base.query(u))
        base.table *= 1 - DECAY
        base.table += DECAY * now.table
        j = int(np.argmax(z))
        return float(z[j]), int(u[j])

    def __call__(self, src, dst, proto):
        n = max(len(src), 1)
        self.hll.reset()
        self.hll.add(src)
        zd, kd = self._change(dst, 0)
        zp, kp = self._change(dst >> np.uint64(8), 1)
        self.top = (kd, kp)
        return np.array([np.log1p(len(src)), (proto == SYN).sum() / n, (proto == UDP).sum() / n,
                         np.log1p(self.hll.count()), zd, zp])
