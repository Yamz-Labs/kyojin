"""Framework-neutral fakes for the engine tests: a numpy device and a runner whose next token is a hash of the whole history (a lost / repeated / misplaced token changes everything after it)."""
import numpy as np

from kyojin_core import device as DEV

V = 97


def nxt(hist):
    return (sum((i + 3) * t for i, t in enumerate(hist)) * 31 + len(hist)) % V


def onehot(rows):
    out = np.zeros((len(rows), V), np.float32)
    for r, t in zip(out, rows):
        r[t] = 10.0
    return out


class NpDevice(DEV.Device):
    def ids(self, toks):
        return np.asarray(toks, dtype=np.int32)

    def stack(self, xs):
        return np.stack(xs)

    def rng_key(self, seed):
        return np.random.default_rng(int(seed))

    def rng_split(self, key):
        return key, key

    def sample_rows(self, logits, params, keys):
        out = []
        for i, p in enumerate(params):
            row = np.asarray(logits[i], dtype=np.float64)
            if p.greedy:
                out.append(int(row.argmax()))
            else:
                z = (row - row.max()) / p.temperature
                pr = np.exp(z); pr /= pr.sum()
                out.append(int(keys[i].choice(len(pr), p=pr)))
        return np.asarray(out, dtype=np.int32)


class Fake:
    kind = "fake"
    max_rows = 8

    def make_cache(self):
        return {"h": []}

    def snapshot(self, cache):
        return self.fork(cache)

    def restore(self, snap):
        return self.fork(snap)

    def fork(self, cache):
        return {"h": list(cache["h"])}

    def prefill_chunk(self, cache, ids):
        cache["h"].extend(ids)
        return onehot([nxt(cache["h"])])

    def batch(self, caches):
        return list(caches)

    def unbatch(self, bc, n):
        return list(bc)

    def step(self, bc, tokens):
        for c, t in zip(bc, tokens.tolist()):
            c["h"].append(int(t))
        return onehot([nxt(c["h"]) for c in bc])

    def nbytes(self, cache):
        return sum(8 * len(c["h"]) for c in cache) if isinstance(cache, list) else 8 * len(cache["h"])

    def seg_bytes(self, cache):
        return 0

    def shared_parts(self, cache):
        return {}

    def draft_snapshot(self, d):
        return None


def collect(h, timeout=120):
    """drain a Handle: -> (tokens, reason, stats)"""
    import time
    toks = []
    t0 = time.time()
    while time.time() - t0 < timeout:
        ev = h.events.get(timeout=timeout)
        if ev[0] == "tok":
            toks.append(ev[1])
        else:
            return toks, ev[1], ev[2]
    raise TimeoutError
