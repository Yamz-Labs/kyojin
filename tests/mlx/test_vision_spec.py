"""Drafts go on after an image (MLX): the drafter of a lone lane arms on an image prompt, reads the tokens and taps the model read, and the served tokens are the
plain ones. The virtual ids of an image are prefix keys: two images read as the same tokens, only the keys tell their taps apart."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from tests.backends.test_mlx_graph_mtp import D, V, _engine, _weights  # noqa: E402
from tests.mlx.test_vision_overlay import _span  # noqa: E402

TID, START, N = 2, 6, 5


@pytest.fixture(autouse=True)
def _fp32_stream(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


def _image(seed):
    rows = mx.array((np.random.default_rng(seed).normal(size=(N, D)) * 0.3).astype(np.float32))
    mx.eval(rows)
    sp = _span(START, rows)
    sp.vision.image_token_id = TID
    return sp, [(1 << 30) + 100 * seed + i for i in range(N)]


def _prompt(seed, head, tail):
    sp, vids = _image(seed)
    return dict(ids=head + vids + tail, real_ids=head + [TID] * N + tail, vl=[sp])


def _serve(eng, n=14, **kw):
    h, toks = eng.submit(max_new=n, **kw), []
    while (ev := h.events.get(timeout=120))[0] == "tok":
        toks.append(ev[1])
    assert ev[0] == "done", ev
    return toks, ev[2]


def _run(w, spec, prompts, seen=None):
    eng = _engine(w, spec)
    eng.vision_ok = True
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        out = []
        for p in prompts:
            if seen is not None:
                dr = eng.drafter
                feed, rows = type(dr).feed, []
                dr.feed = lambda taps, pos0=None: (rows.append((pos0, int(taps.shape[0]))), feed(dr, taps, pos0))[1]
            out.append(_serve(eng, **p))
            if seen is not None:
                seen.append((list(dr.ids[:len(p["ids"])]), [r for r in rows if r[0] is not None]))
        return out
    finally:
        eng.stop()


def test_drafts_go_on_after_the_image():
    w, _, _ = _weights()
    rng = np.random.default_rng(4)
    head, tail = ([int(t) for t in rng.integers(3, V, k)] for k in (START, 12))
    prompts = [_prompt(1, head, tail), _prompt(2, head, tail), dict(ids=head + tail), _prompt(1, head, tail + [9, 8, 7])]
    seen = []
    plain, spec = _run(w, False, prompts), _run(w, True, prompts, seen)
    for p, (tp, _), (ts, ev), (ids, rows) in zip(prompts, plain, spec, seen):
        assert ts == tp
        assert ev.get("spec") == "mtp" and ev["spec_rounds"] > 0, ev
        assert ids == p.get("real_ids", p["ids"])                      # the drafter embeds what the model read, never a virtual id
    assert min(q for q, _ in seen[1][1]) <= START                      # another image: its taps are read, not taken from the last image's state


def test_the_rope_delta_reaches_the_draft_layer():
    """the delta of the rows after the images stays on the drafter's executor through a reset, and a text prompt takes it back to 0"""
    from kyojin_core.spec.heads import paired_mtp as GM
    from kyojin_core.spec.tap_prompt import TapPromptMixin
    from tests.backends.test_mlx_graph_mtp import _head
    mx.set_default_device(mx.cpu)

    class Eng(TapPromptMixin):
        pc_on, _pc_draft = False, None

        def _tap_tail_chunks(self):
            return 0, [mx.zeros((4, D))], 4
    dr = GM.ConfMtpDrafter(_head(_weights()[0]))
    Eng()._draft_ingest(dr, [1, 1 << 30, 3, 4], text=[1, TID, 3, 4], delta=-3)
    assert dr.ex.rope_delta == -3 and dr.ids == [1, TID, 3, 4]
    Eng()._draft_ingest(dr, [1, 2, 3, 4])
    assert dr.ex.rope_delta == 0
