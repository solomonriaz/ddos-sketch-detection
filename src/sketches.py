"""Streaming sketches, vectorised over batches of keys.

- CountMin (Cormode & Muthukrishnan, 2005): estimates of per-key counts
  that never underestimate; with width w and depth d, the error exceeds
  (e / w) * N with probability at most e^-d.
- HyperLogLog (Flajolet et al., 2007): distinct counts with relative
  standard error about 1.04 / sqrt(m) for m registers, with the usual
  small-range (linear counting) correction.

Keys are non-negative integers (IPv4 addresses fit). Hashing is a
multiply-xorshift mix of the key with a per-row seed, in uint64.
"""
import numpy as np

M1 = np.uint64(0xBF58476D1CE4E5B9)
M2 = np.uint64(0x94D049BB133111EB)


def mix(x, seed):
    """splitmix64 finaliser applied to key ^ seed: a good 64-bit hash."""
    z = (np.asarray(x, dtype=np.uint64) ^ np.uint64(seed)) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * M1
        z = (z ^ (z >> np.uint64(27))) * M2
    return z ^ (z >> np.uint64(31))


class CountMin:
    def __init__(self, width, depth, seed=0):
        self.w, self.d = width, depth
        self.seeds = [int(s) for s in np.random.default_rng(seed).integers(1, 2**63, depth)]
        self.table = np.zeros((depth, width), dtype=np.int64)

    @property
    def bytes(self):
        return self.w * self.d * 4  # 32-bit counters are enough per window

    def add(self, keys, counts=None):
        counts = np.ones(len(keys), dtype=np.int64) if counts is None else counts
        for r, s in enumerate(self.seeds):
            np.add.at(self.table[r], (mix(keys, s) % np.uint64(self.w)).astype(np.int64), counts)

    def query(self, keys):
        est = None
        for r, s in enumerate(self.seeds):
            v = self.table[r][(mix(keys, s) % np.uint64(self.w)).astype(np.int64)]
            est = v if est is None else np.minimum(est, v)
        return est

    def reset(self):
        self.table[:] = 0


class HyperLogLog:
    def __init__(self, p, seed=0):
        self.p, self.m = p, 1 << p
        self.seed = int(np.random.default_rng(seed + 1000).integers(1, 2**63))
        self.reg = np.zeros(self.m, dtype=np.uint8)
        self.alpha = 0.7213 / (1 + 1.079 / self.m)

    @property
    def bytes(self):
        return self.m * 6 // 8  # 6-bit registers

    def add(self, keys):
        h = mix(keys, self.seed)
        idx = (h >> np.uint64(64 - self.p)).astype(np.int64)
        bits = 64 - self.p
        low = h & np.uint64((1 << bits) - 1)
        # rank = 1 + number of leading zeros of `low` within `bits` bits.
        # frexp gives the exponent e with low = f * 2^e, 0.5 <= f < 1.
        _, e = np.frexp(low.astype(np.float64))
        rank = np.where(low == 0, bits + 1, bits - e + 1).astype(np.uint8)
        np.maximum.at(self.reg, idx, rank)

    def count(self):
        est = self.alpha * self.m**2 / np.sum(2.0 ** -self.reg.astype(float))
        zeros = int((self.reg == 0).sum())
        if est <= 2.5 * self.m and zeros:
            return self.m * np.log(self.m / zeros)  # linear counting
        return est

    def merge(self, other):
        np.maximum(self.reg, other.reg, out=self.reg)

    def reset(self):
        self.reg[:] = 0
