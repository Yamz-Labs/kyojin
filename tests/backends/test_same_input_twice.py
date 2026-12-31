# SPDX-License-Identifier: MIT
"""R15c GPU form: the same input twice gives the same bits, for every pack family of tests/pack_families.REGISTRY (parametrised from
the registry, no list by hand). One teacher-forced chunked prefill + one T=1 decode step runs twice on the GPU; the last-row logits and
the step logits must be bit-identical. Skipped when torch has no GPU or no pack of that family is installed ($KYOJIN_GPU_PACKS,
default ~/models). The CPU form is tests/graph/test_chunk_invariance.py."""
import os

import pytest

torch = pytest.importorskip("torch")
from tests import pack_families  # noqa: E402

FAMILIES = pack_families.families()

PROSE = (
    "A prefill pass over a long prompt splits the tokens into chunks whose size decides how many times the weights are "
    "streamed from memory. The engine reads the model once per chunk, writes the keys and values into the cache, and "
    "keeps the running recurrence state for the linear attention layers. When the prompt is far longer than the chunk, "
    "the same expert matrices are reconstructed and multiplied again for every piece of the text. A larger chunk "
    "amortizes that traffic, but the transient activations of the dense layers grow with the row count, so the memory "
    "plan has to choose the largest size that still fits beside the cache and the decoder rows. The comparison below "
    "feeds the same deterministic text at two chunk sizes and prints the greedy continuation together with the "
    "distance between the final logits, so a change in rounding or in the chunk boundaries shows up immediately. "
)


@pytest.mark.parametrize("family", FAMILIES)
def test_same_input_twice_same_bits(family):
    if not torch.cuda.is_available():
        pytest.skip("no GPU (the CPU form is tests/graph/test_chunk_invariance.py)")
    pack = pack_families.gpu_pack(family)
    if pack is None:
        pytest.skip(f"no {family} pack under $KYOJIN_GPU_PACKS / ~/models")
    gib = 1 << 30
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(pack) for f in fs if not os.path.islink(os.path.join(d, f)))
    total = torch.cuda.get_device_properties(0).total_memory
    if size > total:       # expert stacks stream from host through the bounded MxStack cache: the 1200-token prefill re-dequantizes them per chunk (26+ min on 24 GiB)
        pytest.skip(f"{family}: pack {size / gib:.1f} GiB > total VRAM {total / gib:.1f} GiB (experts cannot stay resident; not a same-input check, a host-dequant benchmark)")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from kyojin_core.server.graph_engine import load_pack
    pk = load_pack(pack, "cuda", None)
    eng = BatchGraphEngine.from_pack(pk, 4096, slots=1)
    pool = eng.pool
    pool.close(eng.sid)
    ids = []
    while len(ids) < 1200:
        ids.extend(pk.tokenizer.encode(PROSE))
    ids = ids[:1200]

    def run():
        pool.chunk = 512                                         # 3 chunks: the prefill kernels, not one whole-prompt pass
        sid = pool.open()
        try:
            lg = pool.prefill(sid, ids).detach().float().cpu().clone()
            st = pool.decode_round({sid: int(lg.argmax())})[sid].detach().float().cpu().clone()
        finally:
            pool.close(sid)
        return lg, st

    a = run()
    b = run()
    assert torch.equal(a[0], b[0]), f"{family}: prefill logits differ, max_abs {(a[0] - b[0]).abs().max().item():.4e}"
    assert torch.equal(a[1], b[1]), f"{family}: T=1 step logits differ, max_abs {(a[1] - b[1]).abs().max().item():.4e}"
