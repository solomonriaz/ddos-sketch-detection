# DDoS detection from sampled traffic with a few kilobytes of state

[![tests](https://github.com/solomonriaz/ddos-sketch-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/ddos-sketch-detection/actions/workflows/tests.yml)

An edge network sees attacks only through sampled packets, and it has to answer two questions every second: *is something wrong*, and *who is being hit*. The second question needs per-destination state, which grows with the address space. Streaming sketches keep that state at a fixed size. This repo measures what the size costs:

- **detection**: was the attack flagged, and how fast;
- **attribution**: does the key with the biggest change at the first alarm point at the victim;
- **false alarms**, at a fixed budget.

Every sketch size is checked against exact counting and against a detector with no per-key state at all.

**Result.**

- Per-destination change features lift detection from 78% to 97% at the same false-alarm budget. Most of the gain is on small attacks (10 → 17 of 19).
- A 25 KB Count-Min sketch matches exact counting on detection, delay and attribution. Exact counting peaks at 83 KB.
- Smaller sketches degrade: at 4 KB the right victim is named 90% of the time; at 1 KB, 48%.
- The two attack types held out from all design work, carpet bombing and pulse waves, are caught at the same rate as the rest.

## Method

**Traffic** ([`src/traffic.py`](src/traffic.py)). The simulator produces sampled packets, about 2,000 per second, each with a source, destination and protocol. The benign traffic has:

- Zipf-popular destinations: 4,096 addresses in 16 /24s.
- Zipf-popular sources, drawn from 300,000.
- A daily rate cycle with slow drift.
- Flash crowds: legitimate 3–10× surges to one address from new users, with more SYNs. They are not attacks, and alarming on them counts as a false alarm.

Attacks last 2–7 minutes at 0.5–50% of the benign packet rate, log-uniform, so most are small:

| attack | what changes | used for |
|---|---|---|
| UDP flood | UDP to one address from a 5,000-host botnet | design |
| SYN flood | spoofed SYNs to one address | design |
| HTTP flood | ordinary TCP from the botnet to one address: the protocol mix barely moves | design |
| carpet bombing | UDP spread evenly over all 256 addresses of a /24 | **held out** |
| pulse wave | UDP flood, 10 s on / 50 s off | **held out** |

**Features, per second** ([`src/features.py`](src/features.py)):

- Aggregate: log packets, SYN share, UDP share, and log distinct sources.
- Change: for every destination address and every /24 seen this second, a Poisson z-score of its count against a slowly decayed baseline (5-minute time constant). The feature is the maximum. This is sketch-based change detection ([Krishnamurthy et al., IMC 2003](https://dl.acm.org/doi/10.1145/948205.948236)).
  - **Exact** keeps a baseline per key.
  - **Sketched** keeps two Count-Min tables per key type with the same hash functions: this second's counts and the decayed baseline, which is linear, so the whole table decays. It also keeps a HyperLogLog for distinct sources.

**Detectors** ([`src/detect.py`](src/detect.py)):

- Each feature is standardised against a Holt (level and trend) baseline with a 100 s time constant. The baseline freezes while a feature is more than 4σ out, for at most 2 minutes.
- **CUSUM**: one-sided CUSUMs, plus downward ones on the protocol shares, alarm when any statistic crosses *h*. They then restart, so one long attack cannot hold the alarm on into the next.
- **Isolation Forest**: run on the same standardised features and smoothed over the last 5 s.
- Each detector's threshold is set on two benign calibration days (flash crowds, no attacks) to at most one false alarm per 4-hour day. An alarm left on counts as one false alarm per started minute.
- The test set is 8 four-hour days with 64 attacks and 16 flash crowds.

## Results

From `metrics.json`. CUSUM:

| features | state | detected | small attacks (<2% of traffic) | victim named at first alarm | median delay | false alarms / day (test) |
|---|---|---|---|---|---|---|
| aggregate only | 0 B | 78.1% | 10 / 19 | — | 8 s | 2.38 |
| + change, Count-Min 32×2, HLL 2^4 | 1.0 KB | 81.3% | 7 / 19 | 48.1% | 1 s | 1.88 |
| + change, Count-Min 128×2, HLL 2^6 | 4.1 KB | 90.6% | 13 / 19 | 89.7% | 1 s | 1.88 |
| + change, Count-Min 512×3, HLL 2^8 | 24.8 KB | **96.9%** | 17 / 19 | **100%** | 0 s | 2.00 |
| + change, Count-Min 2048×4, HLL 2^10 | 131.8 KB | 96.9% | 17 / 19 | 98.4% | 0 s | 2.50 |
| + change, exact | 83.2 KB (peak) | 96.9% | 17 / 19 | 100% | 0 s | 2.38 |

The "victim named" column for aggregate only uses the exact change features' top key at the alarm time. With no per-key state, an aggregate detector cannot name anyone.

By attack type, detected / total:

| | UDP | SYN | HTTP | carpet (held out) | pulse (held out) |
|---|---|---|---|---|---|
| CUSUM, aggregate only | 8/8 | 13/14 | 10/11 | 10/15 | 9/16 |
| CUSUM, Count-Min 32×2 | 6/8 | 10/14 | 10/11 | 13/15 | 13/16 |
| CUSUM, Count-Min 128×2 | 7/8 | 12/14 | 10/11 | 13/15 | 16/16 |
| CUSUM, Count-Min 512×3 | 8/8 | 14/14 | 11/11 | 13/15 | 16/16 |
| CUSUM, exact | 8/8 | 14/14 | 11/11 | 13/15 | 16/16 |
| Isolation Forest, aggregate only | 7/8 | 11/14 | 9/11 | 11/15 | 13/16 |
| Isolation Forest, exact | 8/8 | 14/14 | 11/11 | 13/15 | 16/16 |

- **Per-key state is what finds small attacks.** Aggregate counters miss 9 of the 19 smallest attacks, and pulse waves (on only 1/6 of the time) are the hardest for them. The change features catch 17 of 19 and alarm in the first second.
- **A sketch with about 30% of exact's peak memory is as good as exact.** At 24.8 KB, detection, delay and attribution match exact counting.
  - At 4 KB and below, collisions do two things. They inflate the baseline of the victim's bucket, which hides small attacks. They also let a heavy benign destination that shares a bucket win the "top change" slot, which names the wrong victim.
  - The 1 KB sketch is *worse* than no per-key state on SYN and UDP floods. Its noisy change features take part of the threshold budget. Too small a sketch is not free.
- **Isolation Forest adds nothing over CUSUM** on the same features: 96.9% in both cases, with a median delay of 2 s against 0 s.
- **The false-alarm budget did not hold on the test days.** Thresholds set for ≤1 false alarm per day on two calibration days gave 1.9–2.5 per day on test for CUSUM. Two benign days are too few to set a threshold for a rare event, and production calibration would need weeks. No detector ever alarmed on a flash crowd.

**Sketch error bounds, checked in the tests:**

- Count-Min never underestimates, and it exceeds the (e/w)·N error bound for at most e^−d of keys ([Cormode & Muthukrishnan, 2005](https://doi.org/10.1016/j.jalgor.2003.12.001)).
- HyperLogLog's relative error at 2^10 registers is within 1.3× of 1.04/√m, with no bias, and merging works.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                 # 8 tests, ~5 s
python experiment.py      # ~35 min on an M4 (3 processes); writes metrics.json
```

`experiment.py` caches each day's features in `data/`, so a second run only redoes calibration and scoring.

## Limitations

- **The traffic is simulated.** It is sampled-packet-shaped but synthetic. Real traffic has many more destinations, IPv6, and benign shifts (deployments, cache purges, bots) that this does not model. The memory numbers scale with the number of keys. Here exact state is only 83 KB, because there are only 4,096 destinations. The case for sketches gets stronger as the key space grows, but the sketch width needed grows with the number of *heavy* keys, and that was not measured at scale.
- **The test set is small.** 64 attacks over 8 days, so each per-type cell has 8–16 attacks. Differences of one or two detections are noise.
- **Attribution is the top-changing key at the first alarm.** Carpet attacks are attributed by /24. An attack spread over many prefixes would need a different summary.
- **The thresholds are not reliable.** As noted, they come from only two benign days.

## Data

No data are downloaded. All traffic is generated by [`src/traffic.py`](src/traffic.py) from seeds.

## License

MIT
