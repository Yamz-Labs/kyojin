"""HY 4.1 image positions on its real config.json (rope_parameters nested per layer type, merged rows closed by a newline token).
Oracles: transformers HYV4VLModel.get_rope_index / HYV4VLRotaryEmbedding / HYV4VLImageProcessorPil. CPU, small random weights.
Text invariants: a text run feeds no rope_pos and is bit-identical to the 1-D graph; one offset on every position changes nothing
(it does as soon as queries and keys are roped at different positions)."""
import json
import os
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import mrope as GM                          # noqa: E402
from kyojin_core.graph.builders import build                       # noqa: E402
from kyojin_core.vision import mrope as VM                         # noqa: E402
from kyojin_core.weights import hf_config as HC                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "..", "weights", "fixtures", "hy41_flash_config.json")
MERGE = 2


def real():
    with open(REAL) as f:
        return json.load(f)


def real_builder_config():
    cfg = dict(real(), engram_token_map=np.arange(16))
    return HC.apply(cfg, HC.table_for("hy_v4_flash"))


# ---------------------------------------------------------------- the config
def test_section_of_the_real_config():
    assert GM.section(real()) == ((12, 10, 10), True)
    assert GM.section(real_builder_config()) == ((12, 10, 10), True)        # the builder config keeps what the graph needs


def test_section_per_layer_type_must_agree():
    a = {"mrope_section": [12, 10, 10], "mrope_interleaved": True}
    with pytest.raises(ValueError, match="disagree"):
        GM.section({"rope_parameters": {"sliding_attention": a, "deepseek_sparse_attention": dict(a, mrope_section=[16, 8, 8])}})
    with pytest.raises(ValueError, match="disagree"):
        GM.section({"rope_parameters": {"sliding_attention": a, "deepseek_sparse_attention": {"rope_theta": 1e4}}})
    assert GM.section({"rope_parameters": {"sliding_attention": {"rope_theta": 1e4}, "full_attention": {"rope_theta": 1e6}}}) is None


def test_the_real_graph_declares_rope_pos_and_ropes_its_keys():
    g = build(real_builder_config())
    assert g.inputs == ("tokens", "pos", "rope_pos") and GM.ropes_keys(g)


def test_the_tower_contract_turns_mrope_on(tmp_path):
    from kyojin_core.vision.vit_common import vit_contract_meta
    (tmp_path / "config.json").write_text(json.dumps(real()))
    assert vit_contract_meta(str(tmp_path))[-1] is True


# ---------------------------------------------------------------- positions against transformers
def reference_positions(grids, gaps):
    """HF get_rope_index of text(gaps[0]) image text(gaps[1]) image ... text(gaps[-1]); -> (pos [3, T], delta, spans)"""
    M = pytest.importorskip("transformers.models.hy_v4_vl.modeling_hy_v4_vl").HYV4VLModel
    me = types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=MERGE)))
    me.get_vision_position_ids = M.get_vision_position_ids.__get__(me)
    types_, spans = [0] * gaps[0], []
    for (t, h, w), gap in zip(grids, gaps[1:]):
        spans.append((len(types_), (t, h, w)))
        types_ += [1] * (t * (h // MERGE) * (w // MERGE + 1)) + [0] * gap
    tt = torch.tensor([types_])
    pos, delta = M.get_rope_index(me, input_ids=torch.zeros_like(tt), mm_token_type_ids=tt, image_grid_thw=torch.tensor(grids))
    return pos[:, 0].numpy(), int(delta[0, 0]), spans


CASES = [([(1, 4, 6)], (3, 3)), ([(1, 26, 40)], (5, 2)), ([(1, 2, 12)], (1, 4)), ([(1, 12, 2), (1, 8, 8)], (2, 1, 3)),
         ([(2, 4, 6)], (2, 2))]


@pytest.mark.parametrize("grids,gaps", CASES)
def test_rope_index_with_the_newline_column(grids, gaps):
    ref, delta, spans = reference_positions(grids, gaps)
    pos, d = VM.rope_index(ref.shape[1], spans, MERGE, newline=True)
    assert np.array_equal(pos, ref) and d == delta


def test_the_tower_passes_its_row_layout():
    from kyojin_core.graph.vision_towers import VitServe
    from kyojin_core.vision.vit_config import VitConfig
    me = types.SimpleNamespace(mrope=True, vcfg=VitConfig.from_hf(real()["vision_config"]))
    ref, delta, spans = reference_positions([(1, 4, 6)], (3, 3))
    pos, d = VitServe.positions(me, [0] * ref.shape[1], spans)
    assert np.array_equal(pos, ref) and d == delta == -4


def _hf_rope(x, positions, theta):
    """transformers' rotation of x [T, D] (D rotary dims) at positions [3, T]"""
    H = pytest.importorskip("transformers.models.hy_v4_vl.modeling_hy_v4_vl")
    emb = types.SimpleNamespace(mrope_section=[12, 10, 10])
    inv = 1.0 / (theta ** (torch.arange(0, x.shape[1], 2, dtype=torch.float) / x.shape[1]))
    freqs = positions[:, None, :, None].float() * inv                              # [3, 1, T, D / 2]
    cos, sin = (H.HYV4VLRotaryEmbedding.recomposition_frequencies(emb, f) for f in (freqs.cos(), freqs.sin()))
    q, _ = H.apply_rotary_pos_emb_interleave(x[None, None], x[None, None], cos, sin)
    half = x.shape[1] // 2                              # HF hands out [all first | all second] of the pairs (q and k alike: same
    return torch.stack((q[0, 0, :, :half], q[0, 0, :, half:]), -1).reshape(x.shape)      # dot products); the engine keeps them paired


@pytest.mark.parametrize("kind", ["sliding_attention", "deepseek_sparse_attention"])
def test_query_and_key_rotations_of_image_rows_match_transformers(kind):
    """q goes through rope_heads at the sectioned positions; k is turned by rope_pos - pos and then roped at pos by the attention"""
    from kyojin_core.backends.torch_ref import TorchRef
    theta = float(real()["text_config"]["rope_parameters"][kind]["rope_theta"])
    ref, _, _ = reference_positions([(1, 8, 10)], (3, 4))
    ref = torch.as_tensor(ref)
    T, D, R = ref.shape[1], 64, 8
    torch.manual_seed(0)
    q, kv = torch.randn(T, D), torch.randn(T, R + D)
    pos = torch.arange(T)
    vals = {"rope_pos": ref.clone(), "pos": pos, "q": q, "kv": kv}
    GM.prepare(vals, real_builder_config())
    be = TorchRef()
    node = lambda block, ins, **p: types.SimpleNamespace(block=block, ins=ins, params=p)
    got_q = be.rope_heads(*GM.node_ins(node("rope_heads", ("q", "pos")), vals), dims=D, base=theta, mode="norm")
    turned = GM.node_ins(node("attn_mla", ("q", "kv", "pos"), rope_dim=D, rope_base=theta), vals)[1]
    got_k = be.rope_heads(turned[:, R:], pos, dims=D, base=theta, mode="norm")
    assert torch.equal(turned[:, :R], kv[:, :R])
    torch.testing.assert_close(got_q, _hf_rope(q, ref, theta), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_k, _hf_rope(kv[:, R:], ref, theta), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------- the resize filter
def test_hy_images_are_resized_with_bicubic_like_the_reference(tmp_path):
    from PIL import Image
    from kyojin_core.vision.preprocess import PreprocessConfig, preprocess
    from kyojin_core.vision.vit_config import VitConfig
    Ref = pytest.importorskip("transformers.models.hy_v4_vl.image_processing_pil_hy_v4_vl").HYV4VLImageProcessorPil
    pack = dict(do_resize=True, image_mean=[.5] * 3, image_std=[.5] * 3, max_pixels=4194304, merge_size=2, min_pixels=4096, patch_size=16,
                resample=1, rescale_factor=1 / 255, size=dict(longest_edge=4194304, shortest_edge=4096), temporal_patch_size=1)
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": pack}))
    vc = real()["vision_config"]
    pp = PreprocessConfig.for_tower(str(tmp_path), vc, VitConfig.from_hf(vc))
    assert pp.resample == Image.Resampling.BICUBIC
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (149, 211, 3), dtype=np.uint8))
    want = np.asarray(Ref(**pack)(images=[img], return_tensors="np")["pixel_values"])
    got = preprocess(img, pp).pixels
    assert got.shape == want.shape and np.abs(got - want).max() * 127.5 <= 1.0


# ---------------------------------------------------------------- the whole graph (small HY model on the torch reference)
IDS_N = 22


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """(graph with mrope, the same pack's 1-D graph, weights)"""
    from tests.weights import test_hy4_hf_pack as H
    from kyojin_core.add import wire
    from kyojin_core.weights.pack_descriptor import PackDescriptor
    d = tmp_path_factory.mktemp("hy4mrope")
    _, h = H.weights()
    H.SY.write_safetensors(str(d / "model.safetensors"), {n: (H.DTYPES[str(a.dtype)], a.shape, np.ascontiguousarray(a)) for n, a in h.items()})

    def config(mrope):
        c = H.config()
        extra = {"mrope_section": [1, 1, 0], "mrope_interleaved": True} if mrope else {}
        c["rope_parameters"] = {k: dict(v, **extra) for k, v in c["rope_parameters"].items()}
        return c
    graphs, W = [], None
    for mrope in (True, False):
        (d / "config.json").write_text(json.dumps(config(mrope)))
        desc = PackDescriptor.from_path(str(d))
        ws = wire.open_ws(str(d), desc.config)
        graphs.append(build(desc.graph_cfg(), wire.graph_names(ws, desc.config)))
        W = wire.torch_weights(ws, "cpu") if W is None else W
    return graphs[0], graphs[1], W


def executor(g, W):
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    from kyojin_core.graph.exec import Executor
    return Executor(g, TorchRef(), W, new_state)


def ids():
    from tests.weights import test_hy4_hf_pack as H
    return torch.tensor(H.IDS[:IDS_N])


def chunks(split):
    return [(0, split)] + [(i, i + 1) for i in range(split, IDS_N)]


def logits(ex, split=13, rope=None):
    out = []
    for a, b in chunks(split):
        extra = {} if rope is None else {"rope_pos": rope(a, b)}
        out.append(ex.run(tokens=ids()[a:b], pos=torch.arange(a, b), head_rows="all", **extra)["logits"].float())
    return torch.cat(out)


def test_text_runs_are_bit_identical_and_feed_nothing(tiny, monkeypatch):
    g, g1, W = tiny
    assert GM.ropes_keys(g) and not GM.wants(g1)
    monkeypatch.setattr(GM, "key_ins", lambda *a: pytest.fail("a text run turned its keys"))
    ex = executor(g, W)
    seen, inner = [], ex._run_plain
    monkeypatch.setattr(ex, "_run_plain", lambda **kw: seen.append(set(kw)) or inner(**kw))
    assert torch.equal(logits(ex), logits(executor(g1, W)))
    assert seen and not any("rope_pos" in s for s in seen)
    assert VM.feed(g, torch.arange(3), 0, None, None) == {} and set(VM.feed(g, torch.arange(3), -4, None, None)) == {"rope_pos"}


@pytest.mark.parametrize("delta", [-4, 9])
def test_one_offset_on_every_position_changes_nothing(tiny, delta):
    g, _, W = tiny
    want = logits(executor(g, W))
    ex = executor(g, W)
    ex.rope_delta = delta                                                          # the executor's own delta (spec verify, batch)
    torch.testing.assert_close(logits(ex), want, atol=2e-4, rtol=2e-4)
    fed = lambda a, b: VM.text_rows(torch.arange(a, b), delta)                     # a runner's rows
    torch.testing.assert_close(logits(executor(g, W), rope=fed), want, atol=2e-4, rtol=2e-4)


def image_rope():
    """3-axis ids of a 22-row prompt with a 2 x 3 (+ newline) image at row 3"""
    pos, delta = VM.rope_index(IDS_N, [(3, (1, 4, 6))], MERGE, newline=True)
    return VM.PromptRope(pos), delta


def test_an_image_prompt_reads_the_same_in_any_chunking_then_decodes(tiny):
    g, _, W = tiny
    pr, delta = image_rope()
    assert delta == -4

    def run(cuts):
        ex, out = executor(g, W), []
        for a, b in zip(cuts, cuts[1:]):
            r = pr.chunk(a, b)
            out.append(ex.run(tokens=ids()[a:b], pos=torch.arange(a, b), head_rows="all", rope_pos=torch.as_tensor(r.pos))["logits"].float())
        ex.rope_delta = pr.delta_at(cuts[-1])
        a = cuts[-1]
        out += [ex.run(tokens=ids()[i:i + 1], pos=torch.arange(i, i + 1), head_rows="all")["logits"].float() for i in range(a, IDS_N)]
        return torch.cat(out)
    whole = run([0, 16])
    torch.testing.assert_close(run([0, 2, 7, 16]), whole, atol=2e-4, rtol=2e-4)
    one_d = logits(executor(g, W), split=16)
    torch.testing.assert_close(whole[:3], one_d[:3], atol=2e-4, rtol=2e-4)          # before the image: the 1-D positions
    assert not torch.allclose(whole[3:], one_d[3:], atol=1e-3)


def test_batched_decode_of_an_image_session_and_a_text_session(tiny):
    from kyojin_core.graph.batch import run_batch
    g, _, W = tiny
    pr, delta = image_rope()

    def prefill():
        a, b = executor(g, W), executor(g, W)
        a.run(tokens=ids()[:16], pos=torch.arange(16), rope_pos=torch.as_tensor(pr.chunk(0, 16).pos))
        b.run(tokens=ids()[:11], pos=torch.arange(11))
        a.rope_delta = delta
        return a, b
    a, b = prefill()
    solo = [ex.run(tokens=ids()[i:i + 1], pos=torch.arange(i, i + 1), head_rows="all")["logits"] for ex, i in ((a, 16), (b, 11))]
    a, b = prefill()
    got = run_batch([a, b], tokens=torch.cat([ids()[16:17], ids()[11:12]]), pos=torch.tensor([16, 11]))["logits"]
    torch.testing.assert_close(got.float(), torch.cat(solo).float(), atol=2e-4, rtol=2e-4)


def test_a_captured_step_is_fed_rope_pos_only_after_an_image(tiny):
    from kyojin_core.engine.graph_decode_inputs import RopeDelta
    from kyojin_core.graph.ops import get_ops
    g, g1, _ = tiny
    o = types.SimpleNamespace(zeros=lambda n, dev: torch.zeros(n, dtype=torch.long),
                              host_long=lambda v: torch.tensor(v, dtype=torch.long))
    assert get_ops("torch") is not None
    rd, pos = RopeDelta(o, g, 2, "cpu"), torch.tensor([5, 9])
    assert rd.feed(pos) == {} and rd.key() == ()
    rd.set([-4, 0])
    assert rd.feed(pos)["rope_pos"][0].tolist() == [1, 9] and rd.key() == (("mrope",),)
    rd.set([0, 0])
    assert rd.feed(pos) == {} and rd.key() == ()
    off = RopeDelta(o, g1, 2, "cpu")
    assert off.feed(pos) == {} and off.key() == ()


def test_a_step_program_takes_rope_rows_only_after_an_image():
    from kyojin_core.engine.stepper_ops import Stepper
    st = types.SimpleNamespace(ex=types.SimpleNamespace(vision=None, rope_delta=0), _rope_keys=True, _capsig=lambda: None,
                               o=types.SimpleNamespace(broadcast=lambda a, s: np.broadcast_to(a, s)))
    key = lambda: Stepper._prog_key(st, 1, "last", True, 64, False)
    assert Stepper._rope_rows(st, np.arange(3)) is None and "mrope" not in key()
    st.ex.rope_delta = -4
    assert Stepper._rope_rows(st, np.arange(5, 7))[0].tolist() == [1, 2] and key()[-1] == "mrope"
    st._rope_keys, st.ex.rope_delta = False, 0                                     # a graph that does not rope its keys: as before
    assert Stepper._rope_rows(st, np.arange(5, 7))[0].tolist() == [5, 6]
