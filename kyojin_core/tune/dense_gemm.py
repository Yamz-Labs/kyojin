"""Dense GEMM route as a self-tuned op (first client of kyojin_core.tune): y[M, N] = x[M, K] @ W^T for a weight the caller can produce
as [N, K] (TN, F.linear's layout) or [K, N] (NN; e.g. a dequantizer that writes either layout for the same cost).

Variants, per key (dtype, N, K, M bucket):
  tn   F.linear at the exact M (a TunableOp table holds that M only if it was tuned at it: a prompt tail rarely is)
  pad  rows copied into a bucket-sized buffer, F.linear at the bucket M (the key a bucket-tuned table holds), output sliced back
  nn   x @ W[K, N] at the exact M
Validity: Close(0, 1e-2) against tn (another kernel changes the fp accumulation order only). Timing inputs are synthetic, at the
mid-bucket M, under the op's scope (backends/gemm_tune.prefill_scope: the TunableOp lookup a served prefill chunk runs with).

    name = dense_gemm.choose(tuner, m, n, k, x.dtype)        # 'tn' | 'pad' | 'nn' (unknown key: 'tn', queued for idle time)
    y = dense_gemm.apply(name, x, w)                          # w laid out as the name says: [N, K] for tn / pad, [K, N] for nn
    name = dense_gemm.stored(dev, m, n, k, dtype)             # the process tuner's measured pick, None when unmeasured (key queued)

The process tuner (one per device, registered for the serving loop's idle step) runs in 'idle' mode: a served request never waits for
timing. With run-to-run determinism on (kyojin_core.determinism), measured picks still apply but nothing is queued, so a pick never
changes inside a process."""
from __future__ import annotations

import contextlib

from kyojin_core.graph.ops import get_ops

from .core import Close, Op

BUCKET = 128
VERSION = 1


def bucket(m: int, b: int = BUCKET) -> int:
    return -(-int(m) // b) * b


def _tn(x, w_nk, w_kn, mb):
    return get_ops("torch").linear(x, w_nk)


def _pad(x, w_nk, w_kn, mb):
    """x padded to mb rows: the GEMM of the bucket's shape, then the first m rows"""
    o, m = get_ops("torch"), x.shape[0]
    if mb <= m:
        return o.linear(x, w_nk)
    return o.linear(o.set_rows(o.new_rows(x, mb), 0, x), w_nk)[:m]


def _nn(x, w_nk, w_kn, mb):
    return x @ w_kn


def _scope(key):
    try:
        from kyojin_core.backends import gemm_tune
    except ImportError:                                             # pragma: no cover
        return contextlib.nullcontext()
    return gemm_tune.prefill_scope(int(key[3]))


def make_op(device="cuda", bucket_rows: int = BUCKET) -> Op:
    def inputs(key):
        from kyojin_core.backends import torch_tune_hooks
        return torch_tune_hooks.dense_gemm_make_inputs(device, bucket_rows)(key)

    return Op(name=f"dense_gemm_b{bucket_rows}", version=VERSION, variants={"tn": _tn, "pad": _pad, "nn": _nn}, reference="tn",
              check=Close(0.0, 1e-2), make_inputs=inputs, margin=0.03, supports=lambda v, key: v != "pad" or int(key[3]) > bucket_rows // 2,
              scope=_scope)


def key_of(m: int, n: int, k: int, dtype, bucket_rows: int = BUCKET) -> tuple:
    return (str(dtype).replace("torch.", ""), int(n), int(k), bucket(m, bucket_rows))


_OPS: dict = {}


def op_for(device, bucket_rows: int = BUCKET) -> Op:
    k = (str(device), bucket_rows)
    if k not in _OPS:
        _OPS[k] = make_op(device, bucket_rows)
    return _OPS[k]


def choose(tuner, m: int, n: int, k: int, dtype, device="cuda", bucket_rows: int = BUCKET) -> str:
    return tuner.pick(op_for(device, bucket_rows), key_of(m, n, k, dtype, bucket_rows))


def stored(device, m: int, n: int, k: int, dtype, bucket_rows: int = BUCKET) -> str | None:
    """measured pick for this GEMM on this machine, or None (unmeasured: queued for the idle step unless determinism is on)"""
    from kyojin_core import tune
    return tune.lookup(device, op_for(device, bucket_rows), key_of(m, n, k, dtype, bucket_rows))


def apply(name: str, x, w, bucket_rows: int = BUCKET):
    """run the chosen variant; w is [N, K] for 'tn' / 'pad', [K, N] for 'nn'"""
    if name == "nn":
        return x @ w
    return _pad(x, w, None, bucket(x.shape[0], bucket_rows)) if name == "pad" else _tn(x, w, None, 0)
