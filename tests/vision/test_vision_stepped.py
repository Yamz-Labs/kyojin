"""A vision encode in steps (vision/base.Stepped, Encode; server/batch_engine._encode_lane), CPU.
- towers: every family's encode_steps() gives the bits of encode(), a yield per block, no grad / inference mode left on between two steps;
- engine: a lone image runs to its end at once; with anyone else to serve it goes a block a tick under the decoders' wall share; every way out
  closes the generator, frees the reservation and the tower, and caches nothing half made."""
import contextlib
import json
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from kyojin_core.backends.torch_vision import towers as TV  # noqa: E402
from kyojin_core.graph import vision as V  # noqa: E402
from kyojin_core.server import batch_engine as BE  # noqa: E402
from kyojin_core.vision import base  # noqa: E402
from kyojin_core.vision.base import Encode, Encoded, drive  # noqa: E402
from tests.server.test_batch_vision import W, collect, greedy, image_request, pool, reference, tower  # noqa: E402

TEXT = [4, 2, 6, 1, 3, 3, 7, 8, 2]


# ---------------------------------------------------------------------------------------------------------------- the four tower families
def _vit(tmp_path):
    pytest.importorskip("transformers")
    from kyojin_core.vision.vit_config import VitConfig
    from tests.vision.test_vit_tower import VC, hf_tower, table
    t = TV.VitTower(VitConfig.from_hf(VC), table(hf_tower()), "cpu")
    x = torch.randn(1 * 4 * 6, 3 * 2 * 4 * 4, generator=torch.Generator().manual_seed(1))
    return t, (x, (1, 4, 6)), VC["depth"], lambda out: [out[0], *out[1]]


def _merger(tmp_path):
    from tests.vision.test_pixtral import L, _image, _pack
    t = TV.PixtralTower.from_pack(_pack(tmp_path), "cpu")
    return t, (t.prepare(_image(24, 40)),), L, lambda out: [out.rows]


def _window(tmp_path):
    from tests.vision.test_vit_rope2d_window import VC, _image, _pack
    t = TV.Rope2dWindowTower.from_pack(_pack(tmp_path), "cpu")
    return t, (t.prepare(_image()),), VC["num_hidden_layers"], lambda out: [out.rows]


def _halfrope_pack(tmp_path, layers=3):
    dim, heads, inter, hid, p, r = 8, 2, 12, 6, 2, 3
    g = torch.Generator().manual_seed(0)
    w = lambda *s: torch.randn(*s, generator=g) * 0.2
    t = {"vision.patch_embed.proj.weight": w(dim, 3 * p * p), "vision.patch_embed.proj.bias": w(dim), "vision.norm.weight": w(dim) + 1,
         "aligner.w1.weight": w(hid, dim * r * r), "aligner.w1.bias": w(hid), "aligner.w2.weight": w(hid, hid), "aligner.w2.bias": w(hid),
         "image_start": w(hid), "image_newline": w(hid), "image_end": w(hid)}
    for i in range(layers):
        pre = f"vision.blocks.{i}."
        t.update({pre + "norm1.weight": w(dim) + 1, pre + "norm2.weight": w(dim) + 1, pre + "attn.wqkv.weight": w(3 * dim, dim),
                  pre + "attn.wqkv.bias": w(3 * dim), pre + "attn.wo.weight": w(dim, dim), pre + "attn.wo.bias": w(dim),
                  pre + "mlp.w1.weight": w(2 * inter, dim), pre + "mlp.w2.weight": w(dim, inter)})
    save_file(t, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": hid, "image_token_id": 3, "vision_config": {
        "model_type": "deepseek_v41_vision", "num_hidden_layers": layers, "hidden_size": dim, "num_attention_heads": heads,
        "intermediate_size": inter, "patch_size": p, "downsample_ratio": r, "min_pixels": 16, "max_image_tokens": 64}}))
    return str(tmp_path)


def _halfrope(tmp_path):
    t = TV.Rope2dVitTower.from_pack(_halfrope_pack(tmp_path), "cpu")
    img = np.random.default_rng(1).integers(0, 256, (20, 28, 3), dtype=np.uint8)
    return t, (t.prepare(img),), 3, lambda out: [out.rows]


FAMILIES = {"vit": _vit, "patch_merger": _merger, "window": _window, "halfrope": _halfrope}


@pytest.mark.parametrize("family", list(FAMILIES))
def test_stepped_encode_is_bit_identical_and_leaves_no_mode_on(tmp_path, family):
    t, args, blocks, tensors = FAMILIES[family](tmp_path)
    want = [x.clone() for x in tensors(t.encode(*args))]
    before = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
    steps, n = t.encode_steps(*args), 0
    while True:
        try:
            next(steps)
        except StopIteration as e:
            got = tensors(e.value)
            break
        n += 1
        assert (torch.is_grad_enabled(), torch.is_inference_mode_enabled()) == before
        x = torch.ones(2, requires_grad=True)                          # other work between two blocks keeps its autograd
        (x * 3).sum().backward()
        assert x.grad.tolist() == [3.0, 3.0]
    assert n == blocks                                                 # one yield per block
    assert (torch.is_grad_enabled(), torch.is_inference_mode_enabled()) == before
    assert len(got) == len(want) and all(torch.equal(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize("family", list(FAMILIES))
def test_a_stepped_encode_closed_half_way_runs_again_to_the_same_bits(tmp_path, family):
    t, args, _, tensors = FAMILIES[family](tmp_path)
    want = [x.clone() for x in tensors(t.encode(*args))]
    steps = t.encode_steps(*args)
    next(steps)
    steps.close()
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
    assert all(torch.equal(a, b) for a, b in zip(tensors(drive(t.encode_steps(*args))), want))


# ---------------------------------------------------------------------------------------------------------------- the first image's weights
def test_the_window_tower_reads_its_weights_a_layer_a_step(tmp_path):
    loaded, args, layers, tensors = _window(tmp_path)
    want = [x.clone() for x in tensors(loaded.encode(*args))]
    fresh, _, _, _ = _window(tmp_path)
    steps = fresh.encode_steps(*args)
    for _ in range(layers):
        next(steps)
    steps.close()                                                      # given up while loading: nothing half read is kept
    assert fresh._hw is None and fresh._m is None
    steps, n = fresh.encode_steps(*args), 0
    while True:
        try:
            next(steps)
        except StopIteration as e:
            got = tensors(e.value)
            break
        n += 1
    assert n == (layers + 1) + layers                                  # decode: before each layer and the adapter; then one per block
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_the_window_tower_places_its_weights_a_layer_a_step(tmp_path, monkeypatch):
    t, _, layers, _ = _window(tmp_path)
    tree = t._weights()
    t.dev = torch.device("meta")                                       # an accelerator for residency: nothing is computed
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 40, 1 << 40))
    total = sum(x.nbytes for x in TV.T._leaves(tree))
    steps, left = t.residency_steps(tree), []
    while True:
        try:
            next(steps)
        except StopIteration as e:
            placed, mover = e.value
            break
        left.append(t.placing)                                         # what is still to copy: not for admission to hand out
    n = len(left)
    assert left == sorted(left, reverse=True) and 0 < left[0] < total and left[-1] == 0 == t.placing
    steps = t.residency_steps(tree)
    next(steps)
    assert t.placing > 0
    steps.close()                                                      # given up half way: nothing stays reserved
    assert t.placing == 0
    assert n == layers and set(placed) == set(tree) and len(placed["layers"]) == layers
    assert all(a.is_meta for a in TV.T._leaves(placed)) and mover(tree["pos"]) is tree["pos"]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (0, 1 << 40))     # no room: host weights, moved at each use
    kept, mover = drive(t.residency_steps(tree))
    assert kept is tree and mover(tree["pos"]).is_meta


def test_before_a_measure_the_estimate_is_the_weights_and_the_image(tmp_path):
    t, args, layers, _ = _window(tmp_path)
    mats = [a for a in TV.T._leaves(t._weights()) if a.ndim == 2]
    assert t.placed_bytes() == sum(a.nbytes for a in mats)
    v = base.Vision(t)
    plan = base.Plan(b"k", args[0], (base.VID_BASE,))
    patches, c = args[0].pixels.shape[0], t.cfg
    act = patches * (c["hidden"] + c["inter"]) * 8 + 4 * V._SCORE_ELEMS
    assert t.DROPS and v.transient_bytes(plan) == act + t.placed_bytes() // layers      # it streams what does not fit
    t.DROPS = False
    assert v.transient_bytes(plan) == act + t.placed_bytes()           # a tower that keeps them: all of them must fit
    job = Encode(v, [plan])
    assert job.need == job.reserved == act + t.placed_bytes()
    job.close()
    drive(t.encode_steps(*args))                                       # placed: the next estimate does not count them again
    assert v.transient_bytes(plan) == act
    v.peak_per_patch = 1000.0                                          # measured: the measure
    assert v.transient_bytes(plan) == patches * 1000
    job = Encode(v, [plan])
    t.placing = 77
    assert job.reserved == patches * 1000 + 77                         # a weight copy under way is reserved on top
    t.placing = 0
    job.close()


# ---------------------------------------------------------------------------------------------------------------- the engine
BLOCKS = 4


class Tower:
    """the toy tower of the served vision tests given `BLOCKS` steps; `log` records them, `hook(i)` runs inside block i"""

    def __init__(self, v, log):
        self.v, self.log, self.hook = v, log, lambda i: None
        self.open, self.most_open, self.closed_early = 0, 0, 0
        v.tower.encode_steps = self.steps

    def steps(self, prep):
        self.open += 1
        self.most_open = max(self.most_open, self.open)
        done = False
        try:
            for i in range(BLOCKS):
                self.log.append(("block", i))
                self.hook(i)
                yield
            out = self.v.tower.encode(prep)
            done = True
            return out
        finally:
            self.open -= 1
            self.closed_early += not done


@pytest.fixture
def served(tmp_path, monkeypatch):
    """-> make(slots, mixed) = (engine driven by hand, vision, tower, weights, log)"""
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 1)

    def make(slots=3, mixed=True, quantum=0.0):
        v, w, log = tower(tmp_path), W(), []
        t = Tower(v, log)
        e = BE.BatchGraphEngine(pool(w, slots + 1), ctx=256, slots=slots, log=lambda *a: None)
        e.vision_ok = True
        if quantum is not None:
            e.ENCODE_QUANTUM_S = quantum
        if not mixed:
            e._mix_budget = lambda: 0
        for name in ("decode_batch", "decode_round", "step_mixed"):
            fn = getattr(e.pool, name)

            def run(*a, _fn=fn, _name=name, **kw):
                assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                log.append(("forward", _name))
                return _fn(*a, **kw)
            setattr(e.pool, name, run)
        tick = e._tick

        def ticked():
            log.append(("tick",))
            return tick()
        e._tick = ticked
        return e, v, t, w, log
    return make


def run(e, until=lambda: False, limit=2000):
    for _ in range(limit):
        if until() or not (e.q or e._busy()):
            return
        e._guarded_step()
    raise AssertionError("the engine did not finish")


def blocks_per_tick(log):
    out = []
    for ev in log:
        if ev[0] == "tick":
            out.append(0)
        elif ev[0] == "block":
            out[-1] += 1
    return [n for n in out if n]


def image(e, v, seed=4, max_new=4, **kw):
    ids, spans, real = image_request(v, seed=seed)
    return e.submit(ids, max_new=max_new, vl=spans, real_ids=real, sampling=greedy(), **kw), spans, real


def text(e, ids=TEXT, max_new=4):
    return e.submit(ids, max_new=max_new, sampling=greedy())


def decoding(e, h):
    return any(ln.s is h.session and ln.nxt is not None for ln in e._lanes())


def clean(e, v, t):
    """nothing of an encode is left"""
    return e._enc is None and v.job is None and e._encode_reserved() == 0 and t.open == 0


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed pass", "lone prefiller"])
def test_a_lone_image_runs_every_block_at_once(served, mixed):
    e, v, t, w, log = served(mixed=mixed)
    released = v.tower.released
    h, spans, real = image(e, v)
    run(e)
    assert collect(h) == reference(w, v, real, spans, 4)
    assert blocks_per_tick(log) == [2 * BLOCKS]                        # both images of the prompt, no tick between two blocks
    assert v.tower.released > released and v.stats["encodes"] == 2 and clean(e, v, t)


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed pass", "lone prefiller"])
def test_decoding_lanes_run_between_two_blocks(served, mixed):
    e, v, t, w, log = served(mixed=mixed)
    ht = text(e, max_new=60)
    run(e, until=lambda: decoding(e, ht))
    hi, spans, real = image(e, v)
    run(e)
    assert collect(ht) == reference(w, v, TEXT, (), 60) and collect(hi) == reference(w, v, real, spans, 4)
    assert set(blocks_per_tick(log)) == {1} and len(blocks_per_tick(log)) == 2 * BLOCKS
    at = [i for i, ev in enumerate(log) if ev[0] == "block"]
    assert all(any(ev[0] == "forward" for ev in log[a:b]) for a, b in zip(at, at[1:]))
    assert clean(e, v, t)


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed pass", "lone prefiller"])
def test_a_request_that_arrives_mid_encode_is_served_after_the_current_block(served, mixed):
    e, v, t, w, log = served(mixed=mixed)
    got = {}

    def hook(i):
        if i == 1 and not got:
            got["h"] = text(e)                                         # from an HTTP thread, while block 1 runs
            log.append(("arrived",))
    t.hook = hook
    hi, spans, real = image(e, v)
    run(e)
    assert collect(got["h"]) == reference(w, v, TEXT, (), 4) and collect(hi) == reference(w, v, real, spans, 4)
    after = log[log.index(("arrived",)) + 1:]
    assert after[0] == ("tick",)                                       # block 1 was the last of that tick
    assert any(ev[0] == "forward" for ev in after[:next(i for i, ev in enumerate(after) if ev[0] == "block")])
    assert blocks_per_tick(log)[0] == 2 and clean(e, v, t)             # nothing but the block it came in during was ahead of it


def test_a_prompt_beside_a_decoder_takes_turns_with_the_tower(served):
    """the debt a block leaves is paid by the decoders; the next free slice is a waiting prompt's, not the next block's"""
    e, v, t, w, log = served()
    clock = [0.0]
    e._clock_now = lambda: clock[0]
    forward = e._forward_decode

    def decode(dec):
        clock[0] += 0.1
        return forward(dec)
    e._forward_decode = decode
    got, long = {}, (TEXT * 12)[:100]

    def hook(i):
        clock[0] += 0.2
        if i == 1 and not got:
            got["h"] = text(e, ids=long)
    t.hook = hook
    ht = text(e, max_new=200)
    run(e, until=lambda: decoding(e, ht))
    hi, spans, real = image(e, v)
    run(e, until=lambda: "h" in got and got["h"].session.n_gen > 0)
    assert got["h"].session.n_gen > 0 and len([ev for ev in log if ev[0] == "block"]) < 2 * BLOCKS      # read while the image was still encoding
    run(e)
    assert collect(got["h"]) == reference(w, v, long, (), 4) and collect(hi) == reference(w, v, real, spans, 4) and clean(e, v, t)


def test_drafting_decoders_keep_decoding_while_the_image_is_in_the_tower(served):
    """engine/tick: the prompts read in a pass of their own (`_drafting`) must not end the tick when the pass has nothing to read"""
    e, v, t, w, log = served()
    ht = text(e, max_new=60)
    run(e, until=lambda: decoding(e, ht))
    e._drafting = lambda dec: True
    hi, spans, real = image(e, v)
    run(e)
    assert collect(ht) == reference(w, v, TEXT, (), 60) and collect(hi) == reference(w, v, real, spans, 4)
    at = [i for i, ev in enumerate(log) if ev[0] == "block"]
    assert all(any(ev[0] == "forward" for ev in log[a:b]) for a, b in zip(at, at[1:])) and clean(e, v, t)


def test_each_block_owes_the_decoders_their_wall_share(served):
    e, v, t, w, log = served()
    clock = [0.0]
    e._clock_now = lambda: clock[0]
    t.hook = lambda i: clock.__setitem__(0, clock[0] + 1.0)            # a block takes 1 s
    forward = e._forward_decode

    def decode(dec):
        clock[0] += 0.1                                                # a decode round 0.1 s
        return forward(dec)
    e._forward_decode = decode
    ht = text(e, max_new=200)
    run(e, until=lambda: decoding(e, ht))
    image(e, v)
    run(e, until=lambda: ("block", 1) in log)
    a, b = log.index(("block", 0)), log.index(("block", 1))
    rounds = sum(1 for ev in log[a:b] if ev[0] == "tick")
    share = e._pf_gate.pf_share
    assert rounds == int(np.ceil((1 - share) / (share * 0.1) - 1e-9))  # 1 s of tower owes 0.2 s, a round pays 0.08 s of it
    run(e)
    assert clean(e, v, t)


@pytest.mark.parametrize("company", [True, False], ids=["with a decoder", "lone"])
def test_every_block_is_waited_for_and_charged_only_when_someone_decodes(served, monkeypatch, company):
    """a device queues a block and returns: without the wait a lone image queues them all, and a request that arrives then waits for the whole image"""
    e, v, t, w, log = served()
    clock, waits = [0.0], []
    e._clock_now = lambda: clock[0]

    def wait():
        waits.append(1)
        clock[0] += 1.0                                                # the block returned at once, the device takes 1 s
    e._encode_wait = wait
    if company:
        ht = text(e, max_new=200)
        run(e, until=lambda: decoding(e, ht))
    image(e, v)
    run(e, until=lambda: ("block", 0) in log)
    assert len(waits) == 1 if company else len(waits) >= sum(ev[0] == "block" for ev in log)
    assert e._pf_gate.pf_debt == pytest.approx(1 - e._pf_gate.pf_share if company else 0.0)
    run(e)
    assert clean(e, v, t)


def test_a_failing_wait_closes_the_job_and_releases_the_tower(served):
    """if _encode_wait raises (async device error), job.close() still runs so vision.job is cleared and the tower can be released"""
    e, v, t, w, log = served()

    def boom():
        raise RuntimeError("async device error")
    e._encode_wait = boom
    h, _, _ = image(e, v)
    run(e)
    ev = h.events.get(timeout=1)
    assert clean(e, v, t) and ev[0] == "done" and ev[1] == "error" and "async device error" in str(ev[2]["error"])


def test_scoped_vision_flash_enables_only_on_listed_rocm_arch_and_checked_heads(monkeypatch):
    """apply_vision_flash scopes experimental AOTriton on vision_flash_arches whether unset or '=1' (only '=0' opts out), keeps flash+mem_efficient
    off globally, enables flash only for checked vision_flash_widths, and keeps MATH query-block operands in fp32 when flash will not serve them."""
    import contextlib
    from kyojin_core.backends.torch_vision import towers as TV

    monkeypatch.setattr(TV, "_VISION_FLASH", [None])
    flags = []

    def fake_torch(hip, arch):
        cuda = types.SimpleNamespace(
            is_available=lambda: True, current_device=lambda: 0,
            get_device_properties=lambda i: types.SimpleNamespace(major=8, minor=6, gcnArchName=arch),
            enable_flash_sdp=lambda v: flags.append(("flash", v)),
            enable_mem_efficient_sdp=lambda v: flags.append(("mem", v)),
        )
        return types.SimpleNamespace(version=types.SimpleNamespace(hip=hip), cuda=cuda, backends=types.SimpleNamespace(cuda=cuda))

    leaf = TV.TorchLeaf()
    leaf.cd = "float16"
    env = {}
    assert not TV.apply_vision_flash(env=env, torch_mod=fake_torch(None, ""))           # CUDA: never touched
    assert not env and not flags and not TV.vision_flash_scoped() and leaf.attn_dtype(72) == "float16"
    assert not TV.apply_vision_flash(env={"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0"}, torch_mod=fake_torch("7.13", "gfx1151:sramecc-"))
    assert not flags and not TV.vision_flash_scoped()
    assert not TV.apply_vision_flash(env={}, torch_mod=fake_torch("7.13", "gfx1100"))   # unlisted ROCm arch
    assert not flags and not TV.vision_flash_scoped()

    preset = {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1"}                           # '=1' already set still takes the scoped path
    assert TV.apply_vision_flash(env=preset, torch_mod=fake_torch("7.13", "gfx1151:sramecc-"))
    assert flags == [("flash", False), ("mem", False)] and TV.vision_flash_scoped()
    flags.clear()
    monkeypatch.setattr(TV, "_VISION_FLASH", [None])

    assert TV.apply_vision_flash(env=env, torch_mod=fake_torch("7.13", "gfx1151:sramecc-"))
    assert env == {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1"}
    assert flags == [("flash", False), ("mem", False)] and TV.vision_flash_scoped()
    assert leaf.attn_dtype(64) == "float16" and leaf.attn_dtype(72) == "float16" and leaf.attn_dtype(128) == "float16"
    assert leaf.attn_dtype(96) == "float32"                                             # unchecked width stays fp32 for MATH

    entered, calls = [], []
    orig_sdpa = leaf.o.sdpa
    monkeypatch.setattr(leaf.o, "sdpa", lambda q, k, v, scale=None: (calls.append((q.shape[-1], scale)), orig_sdpa(q, k, v, scale=scale))[1])
    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", lambda backends: (entered.append(list(backends)), contextlib.nullcontext())[1])

    class _CudaTensor(torch.Tensor):
        is_cuda = property(lambda self: True)

    def mk(hd, dtype):
        torch.manual_seed(hd)
        return torch.randn(1, 2, 6, hd, dtype=dtype), torch.randn(1, 2, 8, hd, dtype=dtype), torch.randn(1, 2, 8, hd, dtype=dtype)

    for hd, expect_w, dtype in ((64, 64, torch.float16), (72, 128, torch.float16), (128, 128, torch.bfloat16)):
        q, k, v = mk(hd, dtype)
        ref = orig_sdpa(q, k, v, scale=hd ** -0.5)
        out = leaf.sdpa(q.as_subclass(_CudaTensor), k.as_subclass(_CudaTensor), v.as_subclass(_CudaTensor))
        assert out.shape == ref.shape and calls[-1] == (expect_w, hd ** -0.5)
        assert (out.float() - ref.float()).abs().max().item() < 1e-3
    assert len(entered) == 3

    for hd, dtype, on_cuda in ((96, torch.float16, True), (128, torch.float32, True), (128, torch.float16, False)):
        q, k, v = mk(hd, dtype)
        if on_cuda:
            q, k, v = (t.as_subclass(_CudaTensor) for t in (q, k, v))
        out = leaf.sdpa(q, k, v)
        assert out.shape[-1] == hd and calls[-1] == (hd, hd ** -0.5)
    assert len(entered) == 3                                                            # unchecked 96, fp32, and CPU stay on MATH


def test_the_wait_is_the_runtimes_synchronize(monkeypatch):
    done = []
    rt = types.SimpleNamespace(accel=lambda: True, synchronize=lambda: done.append(1))
    monkeypatch.setattr(BE, "_rt", lambda: rt)
    BE.BatchGraphEngine._encode_wait(None)
    rt.accel = lambda: False
    BE.BatchGraphEngine._encode_wait(None)
    assert done == [1]


def test_the_gate_settles_a_step_outside_the_slice_accounting():
    from kyojin_core.engine import scheduler as S
    g = S.PrefillShareGate(pf_share=0.8)
    g.begin_tick()
    g.charge(1.0)
    g.end_tick(1.0)                                                    # the tick was the step: nothing paid back, nothing charged twice
    assert g.pf_debt == pytest.approx(0.2)
    g.begin_tick()
    g.end_tick(0.1)
    assert g.pf_debt == pytest.approx(0.12)
    long = S.LongReadGate()
    long.pf_debt = 1.0
    long.begin_tick()
    long.charge(0.5)
    long.end_tick(0.7)                                                 # only the 0.2 s outside the step were the decoders'
    assert long.pf_debt == pytest.approx(0.8)


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed pass", "lone prefiller"])
def test_the_same_pictures_in_two_lanes_are_encoded_once(served, mixed):
    e, v, t, w, log = served(mixed=mixed)
    a, spans, real = image(e, v)
    b, _, _ = image(e, v)
    run(e)
    want = reference(w, v, real, spans, 4)
    assert collect(a) == want and collect(b) == want
    assert v.stats["encodes"] == 2 and t.most_open == 1 and len([ev for ev in log if ev[0] == "block"]) == 2 * BLOCKS
    assert clean(e, v, t)


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed pass", "lone prefiller"])
def test_other_pictures_wait_for_the_tower_one_encode_at_a_time(served, mixed):
    e, v, t, w, log = served(mixed=mixed)
    a, sa, ra = image(e, v, seed=4)
    b, sb, rb = image(e, v, seed=9)
    c = text(e, max_new=30)
    run(e)
    assert collect(a) == reference(w, v, ra, sa, 4) and collect(b) == reference(w, v, rb, sb, 4) and collect(c) == reference(w, v, TEXT, (), 30)
    assert v.stats["encodes"] == 4 and t.most_open == 1 and clean(e, v, t)


def mid_encode(served, **kw):
    """an engine with a decoding lane and an image lane two blocks into the tower"""
    e, v, t, w, log = served(**kw)
    ht = text(e, max_new=60)
    run(e, until=lambda: decoding(e, ht))
    hi, spans, real = image(e, v)
    run(e, until=lambda: ("block", 1) in log)
    assert e._enc is not None and v.job is e._enc[1] and t.open == 1
    return e, v, t, w, log, ht, hi, spans, real


def test_the_room_of_an_encode_in_flight_is_not_admissions(served, monkeypatch):
    e, v, t, w, log, ht, hi, spans, real = mid_encode(served)
    job = e._enc[1]
    assert job.need == max(v.transient_bytes(p) for p in job.plans) and e._encode_reserved() == job.need - job.held > 0
    monkeypatch.setattr(BE._vram, "dev_free_bytes", lambda *a: 10 << 30)
    monkeypatch.setattr(BE._vram, "cached_bytes", lambda: 1 << 30)
    assert e._admit_room() == (11 << 30) - job.reserved
    seen = []
    monkeypatch.setattr(BE, "_rt", lambda: types.SimpleNamespace(accel=lambda: True))
    monkeypatch.setattr(BE.kv_budget, "admit_unmeasured", lambda *a: None)
    monkeypatch.setattr(BE.kv_budget, "admit_bytes", lambda *a, dev_free, **kw: seen.append(dev_free(False)) or False)
    e._vram_admits(e.q[0] if e.q else hi.session)
    assert seen == [(10 << 30) - e._oom_extra - job.reserved]
    monkeypatch.undo()
    run(e)
    assert clean(e, v, t) and collect(hi) == reference(w, v, real, spans, 4)


def _cancel(e, hi):
    hi.cancel()
    e._guarded_step()


def _abandon(e, hi):
    ln = next(ln for ln in e._lanes() if ln.s is hi.session)
    e.lane_store_for(ln).abandon(ln, ln.s, False)


def _stop(e, hi):
    with e.cv:
        e._shutdown(e._drop_live())


def _preempt(e, hi):
    exc = RuntimeError("CUDA out of memory")                           # a decode step of another lane ran out
    exc.rewound = True
    assert e._retry_failed(exc)


@pytest.mark.parametrize("leave", [_cancel, _abandon, _stop, _preempt], ids=["cancel", "abandon", "server stop", "oom recovery"])
def test_every_way_out_closes_the_encode_and_frees_the_tower(served, leave):
    e, v, t, w, log, ht, hi, spans, real = mid_encode(served)
    released = v.tower.released
    leave(e, hi)
    assert clean(e, v, t) and t.closed_early == 1 and v.tower.released > released
    assert not any(v.is_cached(s.plan.key) for s in spans) and v.stats["encodes"] == 0
    if leave is _preempt:                                              # the image lane (or another) goes on: from the first block
        at = len(log)
        run(e)
        assert [ev for ev in log[at:] if ev[0] == "block"][0] == ("block", 0)
        assert collect(hi) == reference(w, v, real, spans, 4) and collect(ht) == reference(w, v, TEXT, (), 60)
        assert clean(e, v, t)


@pytest.mark.parametrize("company", [False, True], ids=["lone", "with a decoder"])
def test_out_of_memory_in_a_block_gives_back_and_starts_from_the_first(served, company):
    e, v, t, w, log = served()
    given, failed = [], []

    def reclaim():
        given.append(e._encode_reserved())
        yield
        given.append(e._encode_reserved())
        yield

    def hook(i):
        if i == 2 and len(failed) < 2:
            failed.append(1)
            raise RuntimeError("CUDA out of memory")
    v.reclaim, t.hook = reclaim, hook
    if company:
        ht = text(e, max_new=60)
        run(e, until=lambda: decoding(e, ht))
    hi, spans, real = image(e, v)
    run(e)
    assert collect(hi) == reference(w, v, real, spans, 4)
    assert [ev[1] for ev in log if ev[0] == "block"][:9] == [0, 1, 2, 0, 1, 2, 0, 1, 2]
    assert v.stats["encodes"] == 2 and e.stats["oom"] == 0 and clean(e, v, t)
    assert len(given) == 2                                             # one reclaim run kept across the restarts, not a new one each


def test_out_of_memory_with_nothing_left_restarts_the_lane_and_caches_nothing_half_made(served):
    e, v, t, w, log = served()
    failed = []

    def hook(i):
        if i == 2 and not failed:
            failed.append(1)
            raise RuntimeError("CUDA out of memory")
    t.hook = hook
    ht = text(e, max_new=60)
    run(e, until=lambda: decoding(e, ht))
    hi, spans, real = image(e, v)
    after = e._retry_failed

    def retry(exc):
        assert exc.rewound and clean(e, v, t) and not any(v.is_cached(s.plan.key) for s in spans)
        return after(exc)
    e._retry_failed = retry
    run(e)
    assert failed and collect(hi) == reference(w, v, real, spans, 4) and collect(ht) == reference(w, v, TEXT, (), 60)
    assert v.stats["encodes"] == 2 and clean(e, v, t)


def test_a_picture_the_cache_gave_up_waits_for_the_job_in_flight(served):
    """its lane was given it once, the cache dropped it since: no second call of the tower between two blocks of another encode"""
    e, v, t, w, log, ht, hi, spans, real = mid_encode(served)
    ids, other, _ = image_request(v, seed=9)
    ex = types.SimpleNamespace(vision=types.SimpleNamespace(spans=other, at=0, done=False))
    e.pool.sess[-1] = {"ex": ex}
    lane = types.SimpleNamespace(sid=-1, encoded={s.plan for s in other})
    calls = v.stats["encodes"]
    assert e._encode_lane(lane, len(ids)) is Encoded.PENDING and v.stats["encodes"] == calls
    del e.pool.sess[-1]
    run(e)
    assert collect(hi) == reference(w, v, real, spans, 4) and clean(e, v, t)


def test_memory_given_back_beside_the_lane_drops_its_encode(served):
    """another lane's pass ran out of memory and the image lane stays: its activations go too, it starts again from the first block"""
    e, v, t, w, log, ht, hi, spans, real = mid_encode(served)
    released = v.tower.released
    e._free_retained()
    assert clean(e, v, t) and t.closed_early == 1 and v.tower.released > released and any(ln.s is hi.session for ln in e._lanes())
    at = len(log)
    run(e)
    assert [ev for ev in log[at:] if ev[0] == "block"][0] == ("block", 0) and collect(hi) == reference(w, v, real, spans, 4)


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed pass", "lone prefiller"])
def test_a_prompt_behind_the_image_lane_is_read_between_the_blocks(served, mixed):
    """no decoder at all: the lane whose image is in the tower is first in line and must not hold the slice"""
    e, v, t, w, log = served(mixed=mixed)
    got, long = {}, (TEXT * 12)[:100]

    def hook(i):
        if i == 1 and not got:
            got["h"] = text(e, ids=long)
    t.hook = hook
    hi, spans, real = image(e, v)
    run(e, until=lambda: "h" in got and got["h"].session.n_gen > 0)
    assert got["h"].session.n_gen > 0 and len([ev for ev in log if ev[0] == "block"]) < 2 * BLOCKS
    run(e)
    assert collect(got["h"]) == reference(w, v, long, (), 4) and collect(hi) == reference(w, v, real, spans, 4) and clean(e, v, t)


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed pass", "lone prefiller"])
def test_the_tick_of_the_first_block_owes_the_block_alone(served, mixed):
    """no prompt slice ran in it: the decode round beside the block is not billed as one"""
    e, v, t, w, log = served(mixed=mixed)
    clock = [0.0]
    e._clock_now = lambda: clock[0]
    t.hook = lambda i: clock.__setitem__(0, clock[0] + 1.0)
    forward = e._forward_decode

    def decode(dec):
        clock[0] += 0.1
        return forward(dec)
    e._forward_decode = decode
    ht = text(e, max_new=200)
    run(e, until=lambda: decoding(e, ht))
    image(e, v)
    run(e, until=lambda: ("block", 0) in log)
    assert 0.0 < e._pf_gate.pf_debt <= (1 - e._pf_gate.pf_share) + 1e-9


def test_a_prompt_slice_that_did_not_run_leaves_no_drafter_taps(served):
    e, v, t, w, log = served(mixed=False)
    ht = text(e, max_new=60)
    run(e, until=lambda: decoding(e, ht))
    asked = []
    e._sub_cuts = lambda ln, a, end: [a + 1]
    e._tap_marks = lambda ln, a, end, cuts: asked.append(list(cuts))
    image(e, v)
    run(e, until=lambda: ("block", 0) in log)
    assert e._enc is not None and asked[-2:] == [[1], []]             # asked for the slice, taken back: it did not run


def test_a_bad_image_mid_encode_ends_only_its_lane(served):
    e, v, t, w, log = served()

    def hook(i):
        if i == 2:
            t.hook = lambda i: None
            raise ValueError("corrupt image")
    t.hook = hook
    ht = text(e, max_new=60)
    run(e, until=lambda: decoding(e, ht))
    hi, _, _ = image(e, v)
    run(e)
    ev = hi.events.get(timeout=1)
    assert ev[0] == "done" and ev[1] == "error" and "corrupt image" in str(ev[2]["error"])
    assert collect(ht) == reference(w, v, TEXT, (), 60) and e.stats["errors"] == 1 and clean(e, v, t)


def test_the_tower_is_kept_while_a_job_holds_it():
    released = []
    fake = types.SimpleNamespace(image_token_id=1, release=lambda: released.append(1), encode=lambda p: None)
    v = base.Vision(fake)
    v.job = object()
    v.release()
    assert not released
    v.release(force=True)
    v.job = None
    v.release()
    assert len(released) == 2


# ---------------------------------------------------------------------------------------------------------------- the measured peak
class Allocator:
    def __init__(self):
        self.active = self.peak = 1000

    def use(self, transient, kept=0):
        self.peak = max(self.peak, self.active + transient)
        self.active += kept

    def active_bytes(self):
        return self.active

    def peak_bytes(self):
        return self.peak

    def reset_peak(self):
        self.peak = self.active


@pytest.mark.parametrize("stepped", [True, False], ids=["stepped", "whole"])
def test_the_peak_is_the_towers_own_not_what_others_allocate_between_two_blocks(stepped):
    rt = Allocator()

    def steps(prep):
        rt.use(500, kept=300)                                          # the patch activations
        yield
        rt.use(700)                                                    # a block's transient on top of them
        yield
        rt.use(200, kept=-200)                                         # the rows stay, the activations go
        return base.VisionOut(np.zeros((4, 2), np.float32))

    plan = base.Plan(b"k", base.Prepared(np.zeros((16, 3), np.float32), (1, 4, 4), 4, b"k"), (base.VID_BASE,))
    fake = types.SimpleNamespace(image_token_id=1, encode=lambda p: drive(steps(p)), encode_steps=steps)
    v = base.Vision(fake)
    v._meter = lambda: rt
    if not stepped:
        v.out(plan)
    else:
        job = Encode(v, [plan])
        need = job.need
        while not job.step():
            assert job.held == 300 and job.reserved == need - 300
            rt.use(10 ** 12, kept=10 ** 9)                             # a decode tick beside the encode
    assert v.peak_per_patch * 16 == (300 + 700) - 100                  # above the larger of before and after, as one whole encode reads
    assert v.job is None


def test_the_three_answers():
    assert {a.value for a in Encoded} == {"ready", "pending", "failed"}


@contextlib.contextmanager
def _nothing():
    yield


def test_the_torch_towers_enter_their_mode_at_each_step():
    """torch's decorator on a generator function wraps every resume (no mode is held across a yield)"""
    @torch.inference_mode()
    def steps():
        inside = [torch.is_inference_mode_enabled()]
        yield
        inside.append(torch.is_inference_mode_enabled())
        return inside
    g = steps()
    next(g)
    assert not torch.is_inference_mode_enabled()
    with _nothing():
        assert drive(g) == [True, True] and not torch.is_inference_mode_enabled()


def test_cold_encode_in_flight_does_not_hold_vram_admission_for_newcomer(served, monkeypatch):
    """on an accelerator before any prefill has measured KV/row bytes, a lane blocked inside the vision tower must not keep `fresh=True`
    and block a newcomer behind the entire encode; once the newcomer is admitted unread, a third request still waits one tick for it"""
    e, v, t, w, log = served(slots=3, mixed=True)
    monkeypatch.setattr(BE, "_rt", lambda: types.SimpleNamespace(accel=lambda: True, synchronize=lambda: None))
    monkeypatch.setattr(BE._vram, "dev_free_bytes", lambda *a: 16 << 30)
    monkeypatch.setattr(BE._vram, "cached_bytes", lambda: 0)
    got = {}

    def hook(i):
        if i == 1 and not got:
            got["h"] = text(e)
            log.append(("arrived",))
    t.hook = hook
    hi, spans, real = image(e, v)
    run(e, until=lambda: "h" in got and got["h"].session.n_gen > 0)
    assert got["h"].session.n_gen > 0 and len([ev for ev in log if ev[0] == "block"]) < 2 * BLOCKS
    # positive contract preserved: an unread non-encoding lane still holds admission while unmeasured
    e2, v2, t2, _, _ = served(slots=3, mixed=True)
    monkeypatch.setattr(BE, "_rt", lambda: types.SimpleNamespace(accel=lambda: True, synchronize=lambda: None))
    h1 = text(e2)
    e2._admit()
    assert len(e2.act) == 1 and e2._enc is None
    assert not e2._vram_admits(text(e2).session)
    run(e)
    assert collect(got["h"]) == reference(w, v, TEXT, (), 4) and collect(hi) == reference(w, v, real, spans, 4) and clean(e, v, t)


def test_vision_quantum_batches_fast_blocks_and_alternates_1_to_1_with_long_prompts(served):
    """default ENCODE_QUANTUM_S packs fast blocks per turn beside decoders (bounding both photo TTFT and worst decoder gap), matches a long prompt's
    slice duration with 1:1 alternation instead of 1:2, and still yields after a single block on newcomer arrival or cancel"""
    # 1. Fast blocks (5 ms x 50) beside a 35 ms decoder: packs ~30 blocks per 0.15 s turn instead of 1 block per round
    e, v, t, w, log = served(quantum=None)
    clock, rounds, gaps, last_dec = [0.0], [0], [], [None]
    e._clock_now = lambda: clock[0]

    def fast_steps(prep):
        for i in range(25):                                            # 2 images x 25 = 50 blocks
            clock[0] += 0.005
            log.append(("block", i))
            yield
        return v.tower.encode(prep)
    v.tower.encode_steps = fast_steps
    for name in ("decode_batch", "decode_round"):
        fn = getattr(e.pool, name)

        def dec(*a, _fn=fn, **kw):
            if last_dec[0] is not None:
                gaps.append(clock[0] - last_dec[0])
            clock[0] += 0.035
            last_dec[0] = clock[0]
            rounds[0] += 1
            return _fn(*a, **kw)
        setattr(e.pool, name, dec)
    ht = text(e, max_new=200)
    run(e, until=lambda: ht.session.n_gen > 3)
    t0, r0 = clock[0], rounds[0]
    gaps.clear()
    hi, spans, real = image(e, v)
    run(e, until=lambda: hi.session.n_gen > 0)
    photo_ttft = clock[0] - t0
    assert photo_ttft < 0.6                                            # was ~2.07 s at 1 block/round
    assert max(blocks_per_tick(log)) >= 20
    assert rounds[0] - r0 >= 1 and max(gaps) <= e.ENCODE_QUANTUM_S + 0.005 + 0.035 + 1e-6
    run(e)
    assert collect(hi) == reference(w, v, real, spans, 4) and clean(e, v, t)

    # 2. Photo (30 x 50 ms) beside a long prompt of 1.0 s slices: 1:1 alternation, quantum tracks slice time, TTFT bounded
    e2, v2, t2, w2, log2 = served(quantum=None)
    c2, sl_n = [0.0], [0]
    e2._clock_now = lambda: c2[0]
    e2._mix_rows = lambda dec, b: 32
    e2._lone_rows = lambda b: 32
    e2._lone_chunk = lambda pre, r: 32

    def mid_steps(prep):
        for i in range(15):                                            # 2 images x 15 = 30 blocks x 50 ms = 1.5 s tower
            c2[0] += 0.05
            log2.append(("block", i))
            yield
        return v2.tower.encode(prep)
    v2.tower.encode_steps = mid_steps
    sm2, pf2 = e2.pool.step_mixed, e2.pool.prefill

    def mixed2(*a, **kw):
        c2[0] += 1.0
        sl_n[0] += 1
        return sm2(*a, **kw)

    def pref2(*a, **kw):
        c2[0] += 1.0
        sl_n[0] += 1
        return pf2(*a, **kw)
    e2.pool.step_mixed, e2.pool.prefill = mixed2, pref2
    long_ids = (TEXT * 28)[:224]
    hl = text(e2, ids=long_ids, max_new=4)
    run(e2, until=lambda: sl_n[0] >= 2)
    t0, s0 = c2[0], sl_n[0]
    hi2, s2, r2 = image(e2, v2)
    turns = []
    while hi2.session.n_gen == 0:
        nb, ns = sum(ev[0] == "block" for ev in log2), sl_n[0]
        e2._guarded_step()
        turns.append((sum(ev[0] == "block" for ev in log2) - nb, sl_n[0] - ns))
    assert c2[0] - t0 <= 5.6                                           # was ~64.5 s at 1 block per 2 slices
    assert sl_n[0] - s0 <= 4
    assert sum(s for _, s in turns[:-1]) <= sum(b > 0 for b, _ in turns[:-1])   # at most 1 prompt slice per tower turn (never 1:2)
    run(e2)
    assert collect(hl) == reference(w2, v2, long_ids, (), 4) and collect(hi2) == reference(w2, v2, r2, s2, 4) and clean(e2, v2, t2)

    # 3. Newcomer in queue or cancel still yields after 1 block even well under ENCODE_QUANTUM_S
    e3, v3, t3, w3, log3 = served(quantum=None)
    c3, arrived = [0.0], {}
    e3._clock_now = lambda: c3[0]

    def hook3(i):
        c3[0] += 0.005                                                 # 5 ms << 150 ms quantum
        if i == 1 and not arrived:
            arrived["h"] = text(e3)
    t3.hook = hook3
    hi3, s3, r3 = image(e3, v3)
    run(e3)
    assert blocks_per_tick(log3)[0] == 2                               # yielded right after block 1 (10 ms < 150 ms)
    assert collect(arrived["h"]) == reference(w3, v3, TEXT, (), 4) and collect(hi3) == reference(w3, v3, r3, s3, 4) and clean(e3, v3, t3)


def test_a_request_held_in_the_queue_cuts_one_tower_turn_not_every_one(served):
    """a queued request that admission holds back (it waits for a shared prefix, for memory) takes one early turn of the tower, then the quantum counts again"""
    e, v, t, w, log = served(slots=4, quantum=None)
    clock = [0.0]
    e._clock_now = lambda: clock[0]

    def hook(i):
        clock[0] += 0.005
    t.hook = hook
    ht = text(e, max_new=60)
    run(e, until=lambda: ht.session.n_gen > 3)
    hi, spans, real = image(e, v)
    held, admits = text(e, max_new=2), e._vram_admits
    e._vram_admits = lambda s: s is not held.session and admits(s)
    run(e, until=lambda: hi.session.n_gen > 0)
    assert blocks_per_tick(log) == [1, 2 * BLOCKS - 1] and held.session.n_gen == 0
    e._vram_admits = admits
    run(e)
    assert collect(held) == reference(w, v, TEXT, (), 2) and collect(hi) == reference(w, v, real, spans, 4) and clean(e, v, t)
