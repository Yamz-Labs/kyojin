"""Reference-correctness harness: our logits vs a reference (llama.cpp or transformers) on fixed prompts.

A model under test and a reference are both `Runner`s:
  logits(ids: list[int]) -> array [len(ids), V]  (float, last axis = vocab)
  generate(ids, n) -> list[int]                  greedy (T=0) continuation
"""
import numpy as np

FIXED_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Explain in one sentence why the sky is blue.",
    "1, 2, 3, 4, 5, 6,",
    "Q: What is 17 * 23?\nA:",
    "Les trois mousquetaires sont",
]


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def kld(ref_logits, test_logits):
    """Mean over positions of KL(ref || test), nats."""
    lp, lq = log_softmax(ref_logits), log_softmax(test_logits)
    if lp.shape != lq.shape:
        raise ValueError("logits shapes differ: %s vs %s" % (lp.shape, lq.shape))
    return float((np.exp(lp) * (lp - lq)).sum(-1).mean())


def top1_agreement(ref_logits, test_logits):
    return float((np.argmax(ref_logits, -1) == np.argmax(test_logits, -1)).mean())


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(test, ref, tokenize, prompts=FIXED_PROMPTS, gen_tokens=32,
            max_kld=None, min_top1=None, min_text_match=0.5):
    """Run all prompts. Bars = the reference gate (add/gate.py): top-1 agreement and mean KLD against the reference's own
    noise floor (reference run twice), same numbers as gate_verdict.tf_verdict. max_kld / min_top1 given = fixed bars
    instead. The T=0 continuations must share a prefix of >= min_text_match of gen_tokens on average."""
    rows = []
    fl_k, fl_a = [], []
    for p in prompts:
        ids = tokenize(p)
        lt, lr = test.logits(ids), ref.logits(ids)
        if max_kld is None:
            lr2 = ref.logits(ids)
            fl_k.append(kld(lr, lr2))
            fl_a.append(top1_agreement(lr, lr2))
        gt, gr = test.generate(ids, gen_tokens), ref.generate(ids, gen_tokens)
        d = first_diff(gt, gr)
        same = len(gt) if d is None else d
        rows.append({"prompt": p[:40], "kld": kld(lr, lt), "top1": top1_agreement(lr, lt),
                     "text_prefix": same / float(max(1, gen_tokens)), "text_first_diff": d})
    mk = sum(r["kld"] for r in rows) / len(rows)
    mt = sum(r["top1"] for r in rows) / len(rows)
    mx = sum(r["text_prefix"] for r in rows) / len(rows)
    if max_kld is None:
        from . import gate
        sk, sa = sum(fl_k) / len(fl_k), 100.0 * sum(fl_a) / len(fl_a)
        j = gate.judge(100.0 * mt, mk, sa, sk)
        max_kld, min_top1 = j["bar_kld"], j["bar_agree_pct"] / 100.0
        extra = {"gate": j}
    else:
        extra = {}
    ok = mk <= max_kld and mt >= min_top1 and mx >= min_text_match
    return dict({"ok": ok, "kld": mk, "top1": mt, "text_prefix": mx, "rows": rows,
                 "thresholds": {"max_kld": max_kld, "min_top1": min_top1, "min_text_match": min_text_match}}, **extra)


class TransformersRef(object):
    """Reference on Hugging Face transformers (lazy import; CPU/GPU as the host has)."""

    def __init__(self, path, dtype="auto"):
        from kyojin_core.backends.torch_add_hooks import TransformersRefImpl
        self._impl = TransformersRefImpl(path, dtype=dtype)
        self.tok = self._impl.tok
        self.model = self._impl.model

    def tokenize(self, s):
        return self._impl.tokenize(s)

    def logits(self, ids):
        return self._impl.logits(ids)

    def generate(self, ids, n):
        return self._impl.generate(ids, n)


class LlamaCppRef(object):
    """Reference on llama.cpp through llama-cpp-python (lazy import), for GGUF repos."""

    def __init__(self, gguf, n_ctx=4096, **kw):
        from llama_cpp import Llama
        self.m = Llama(model_path=gguf, n_ctx=n_ctx, logits_all=True, verbose=False, **kw)

    def tokenize(self, s):
        return self.m.tokenize(s.encode())

    def logits(self, ids):
        self.m.reset()
        self.m.eval(ids)
        return np.array(self.m.scores[:len(ids)], dtype=np.float32)

    def generate(self, ids, n):
        self.m.reset()
        out = []
        for t in self.m.generate(ids, top_k=1, temp=0.0):
            out.append(t)
            if len(out) >= n:
                break
        return out


def make_reference(path, fmt, kind="auto"):
    from kyojin_core.weights.formats import GGUF_FMT
    if kind == "auto":
        kind = "llamacpp" if fmt == GGUF_FMT else "transformers"
    if kind == "llamacpp":
        from .source import gguf_of
        return LlamaCppRef(gguf_of(path))
    return TransformersRef(path)
