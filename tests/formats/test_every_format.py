"""Every weight format the engine claims, loaded and generated through the server's own path on every backend of this machine (tests/formats/packs.py: the
packs, tests/formats/serve.py: the path and the judge). Each format runs once on the plain attention block; each other architecture block runs one format per
loader. A format a backend does not serve must refuse by its name at load."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from tests.formats import packs as P  # noqa: E402
from tests.formats import serve as S  # noqa: E402


def _devices():
    out = ["cpu"]
    try:
        import mlx.core as mx
        if mx.metal.is_available():
            out.append("mlx")
    except ImportError:
        pass
    if torch.cuda.is_available():
        out.append("cuda")                                  # the CUDA build and the ROCm build of torch
    return out


GGUF = ["gguf:" + t for t in P.gguf_types()]
PER_LOADER = ["bf16", "nvfp4", "mxfp4", "fp8_channel", "fp8_block", "int4_affine", "exl3_4_3inst", "exl3_3_mcg", "gguf:F16", "gguf:Q4_K", "gguf:Q8_0", "gguf:IQ4_XS"]
CELLS = [("gqa", f) for f in [*P.ST_FORMATS, *GGUF]] + [(a, f) for a in ("sliding", "moe", "recurrent", "mla") for f in PER_LOADER
                                                       if not (a == "mla" and not f.startswith("gguf:")) and not (a == "sliding" and f.startswith("gguf:"))]
_UNPACKED = ("f32", "f16", "bf16")
MAX_REGRET = 0.25                                          # fp16 kernels against the fp32 reference; a random token costs about 2.5


def refusal(device: str, fmt: str):
    """what the load error must name when this backend does not serve the format, None = it must serve it"""
    if fmt.startswith("gguf:"):
        t = fmt[5:]
        return t if device == "mlx" and t in ("Q8_1", "Q8_K", "TQ1_0", "TQ2_0") else None
    if device == "cpu" and fmt not in _UNPACKED:            # the reference backend reads dense and GGUF tensors only
        return "dequant of "
    return None


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("arch,fmt", CELLS, ids=[f"{a}-{f.replace('gguf:', 'gguf_')}" for a, f in CELLS])
def test_pack_loads_and_generates(tmp_path, device, arch, fmt):
    q, ref = P.write(str(tmp_path), arch, fmt)
    named = refusal(device, fmt)
    if named is not None:
        with pytest.raises(Exception, match=named):
            S.serve(q, device)
        return
    toks = S.serve(q, device)
    assert len(toks) == S.NEW
    r = S.regret(ref, toks)
    assert r <= MAX_REGRET, f"{arch} / {fmt} on {device}: tokens {toks} are {r:.2f} standard deviations below the reference's choice"


WIDE = ["mxfp4", "fp8_channel_half", "fp8_block_half", "gguf:MXFP4", "gguf:Q4_0", "gguf:Q4_1", "gguf:Q5_0", "gguf:Q5_1", "gguf:IQ1_S", "gguf:Q8_0"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("fmt", WIDE, ids=[f.replace("gguf:", "gguf_") for f in WIDE])
def test_wide_matrices_stay_in_their_stored_bytes(tmp_path, monkeypatch, fmt):
    """512 columns, the width the matrix unit's own kernels start at: routed experts and linears run from the pack's bytes, not from an fp16 copy"""
    from kyojin_core.backends import caps, foreign_quant_kernels as FQ, fp4_rows
    unit = caps.of(torch.device("cuda")).matrix_unit
    if not unit or fp4_rows.lib() is None:
        pytest.skip("no matrix unit kernel for this card")
    monkeypatch.setenv("KYOJIN_STORED_ROWS", "1")
    monkeypatch.setattr(P, "D", 512)
    monkeypatch.setattr(P, "FF", 512)
    experts, linears = set(), set()
    up_moe, up_dense = FQ._upload_moe_kq, FQ._upload_dense
    monkeypatch.setattr(FQ, "_upload_moe_kq", lambda *a, **k: (experts.update(getattr(x, "fmt", "") for x in a), up_moe(*a, **k))[1])
    monkeypatch.setattr(FQ, "_upload_dense", lambda o, w, d: (linears.add(w.fmt), up_dense(o, w, d))[1])
    q, ref = P.write(str(tmp_path), "moe", fmt)
    r = S.regret(ref, S.serve(q, "cuda"))
    assert r <= MAX_REGRET, f"{fmt}: tokens are {r:.2f} standard deviations below the reference's choice"
    want = {"fp8_channel_half": "fp8", "fp8_block_half": "fp8b"}.get(fmt, fmt.removeprefix("gguf:").lower())
    assert want in experts, f"experts: {experts}"
    assert want in linears or fmt == "gguf:MXFP4", f"linears: {linears}"            # ggml's MXFP4 blocks: no dense reader, decoded at load


# NVFP4 as stored runs on a kernel of the card, the recurrent block on triton kernels: both are proved there
SHIM_CELLS = [(a, f) for a, f in CELLS if f not in ("nvfp4",) and a != "recurrent"]


@pytest.mark.skipif(torch.cuda.is_available(), reason="the card itself runs these packs")
@pytest.mark.parametrize("arch,fmt", SHIM_CELLS, ids=[f"{a}-{f.replace('gguf:', 'gguf_')}" for a, f in SHIM_CELLS])
def test_cuda_path_without_a_card(tmp_path, monkeypatch, arch, fmt):
    """the CUDA loader and backend on the CPU: a broken constructor or route fails here, before a card sees it"""
    from tests.formats import cuda_shim
    q, ref = P.write(str(tmp_path), arch, fmt)
    cuda_shim.install(monkeypatch)
    lg, _ = cuda_shim.logits(q, S.IDS)
    r = S.gap(S.reference_logits(ref, S.IDS), lg.argmax(-1).tolist())
    assert r <= MAX_REGRET, f"{arch} / {fmt}: a token of the CUDA path is {r:.2f} standard deviations below the reference's choice"
