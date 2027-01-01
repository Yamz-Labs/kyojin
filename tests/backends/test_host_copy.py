# SPDX-License-Identifier: MIT
"""backends/host_copy: which copies take the staged path, and that it gives the same bits (the fault itself needs several processes: state/g70)"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import caps, host_copy as H  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


def test_only_a_listed_architecture_is_lossy(monkeypatch):
    amd, nv = caps._TORCH_GPU_AMD, caps._TORCH_GPU_NV
    assert amd.lossy_host_copy == ("gfx1151",) and nv.lossy_host_copy == ()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for prof, arch, want in ((amd, "gfx1151", True), (amd, "gfx1100", False), (nv, "", False)):
        monkeypatch.setattr(H, "_LOSSY", {})
        monkeypatch.setattr(caps, "current", lambda p=prof: p)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i, a=arch: type("P", (), {"gcnArchName": a, "major": 8, "minor": 6}))
        assert H.lossy("cuda") is want
    assert not H.lossy("cpu")


@pytest.mark.parametrize("arch,value,warned", [("gfx1151", "0", 1), ("gfx1151", "1", 0), ("gfx1151", None, 0), ("gfx1100", "0", 0)])
def test_the_setting_that_brings_the_fault_is_named_once(monkeypatch, recwarn, arch, value, warned):
    monkeypatch.setattr(H, "_LOSSY", {})
    monkeypatch.setattr(caps, "current", lambda: caps._TORCH_GPU_AMD)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: type("P", (), {"gcnArchName": arch, "major": 11, "minor": 5}))
    monkeypatch.delenv("HSA_ENABLE_SDMA", raising=False)
    if value is not None:
        monkeypatch.setenv("HSA_ENABLE_SDMA", value)
    for _ in range(3):
        H.lossy("cuda")
    assert sum("HSA_ENABLE_SDMA=0" in str(w.message) for w in recwarn) == warned


@pytest.mark.parametrize("nbytes,lossy,staged", [(H.SMALL, True, 0), (H.SMALL + 4, True, 1), (H.SMALL + 4, False, 0)])
def test_put_stages_a_large_pageable_copy_of_a_lossy_card_only(monkeypatch, nbytes, lossy, staged):
    calls = []
    monkeypatch.setattr(H, "lossy", lambda dev: lossy)
    monkeypatch.setattr(H, "upload", lambda h, dev, wait=True: calls.append(wait) or h)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: False)
    monkeypatch.setattr(caps, "capturing", lambda: False)
    a = np.arange(nbytes // 4, dtype=np.float32)
    assert np.array_equal(get_ops("torch").put(a, "cpu").numpy(), a) and calls == [True] * staged


@pytest.mark.parametrize("lossy", [True, False])
def test_a_bound_weight_places_itself(monkeypatch, lossy):
    """a pack hands every weight it reads to `ops.to`, the EXL3 linears it has already bound to their kernels too: they are no tensors"""
    from kyojin_core.graph.exl3_block import BoundExl3
    monkeypatch.setattr(H, "lossy", lambda dev: lossy)
    w = BoundExl3()
    assert get_ops("torch").to(w, "cpu") is w and H.move(w, "cuda", non_blocking=True) is w


def test_a_copy_that_must_not_wait_leaves_from_a_pinned_block_of_its_own(monkeypatch):
    """the card is faked: pageable memory goes through a new pinned block each time (torch's host cache holds it until the card has read it)"""
    empty, to, blocks, sent, capturing = torch.empty, torch.Tensor.to, [], [], [False]

    def alloc(*a, pin_memory=False, **k):
        y = empty(*a, **k)
        if pin_memory:
            blocks.append(y)
        return y
    monkeypatch.setattr(torch, "empty", alloc)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: any(self is b for b in blocks))
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: sent.append((self, k.get("non_blocking"))) or to(self, "cpu"))
    monkeypatch.setattr(caps, "capturing", lambda: capturing[0])
    monkeypatch.setattr(H, "lossy", lambda dev: False)
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    for src in (x, x.T, x[:0], x > 3):
        H.move(src, "cuda", non_blocking=True)
        assert sent[-1][0] is blocks[-1] and sent[-1][1] is True and torch.equal(blocks[-1], src)
    assert len(blocks) == 4 and H.pinned(blocks[0], "cuda") is blocks[0]
    was = x.clone()
    a, b = H.pinned(x, "cuda"), H.pinned(x, "cuda")
    x += 1                                                            # the block holds the values of the call
    assert a is not b and a.data_ptr() != b.data_ptr() and torch.equal(a, was) and torch.equal(b, was)
    H.move(x, "cuda")                                                 # a copy the caller waits for: from where it is
    assert sent[-1][0] is x and len(blocks) == 6
    big = torch.zeros(H.PIECE + 1, dtype=torch.uint8)
    assert H.pinned(x, "cpu") is x and H.pinned(big, "cuda") is big
    capturing[0] = True                                               # a capture would record the address of a block freed right after
    assert H.pinned(x, "cuda") is x and len(blocks) == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_queued_copies_arrive_whole_behind_a_busy_stream():
    a = torch.ones((2048, 2048), device="cuda")
    for _ in range(20):
        a = (a @ a) / 2048
    sent = []
    for i in range(64):                                               # one size, so the host cache has every chance to hand a block out too early
        h = torch.full((4096,), float(i))
        sent.append(H.move(h, "cuda", non_blocking=True))
        h.fill_(-1)
    torch.cuda.synchronize()
    assert all(bool((y == i).all()) for i, y in enumerate(sent))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("shape,dtype", [((3, 70001), torch.float32), ((H.PIECE + 1,), torch.uint8), ((2, H.PIECE), torch.float16), ((5 * H.PIECE - 3,), torch.int8)])
def test_the_staged_copy_gives_the_same_bits(shape, dtype):
    x = torch.randint(0, 256, (int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size(),), dtype=torch.uint8).view(dtype).reshape(shape)
    bits = lambda t: t.contiguous().reshape(-1).view(torch.uint8)      # noqa: E731
    for wait in (True, False):
        y = H.upload(x, "cuda", wait)
        assert y.shape == x.shape and y.dtype == dtype and torch.equal(bits(y).cpu(), bits(x)) and torch.equal(bits(H.download(y)), bits(x))
    if x.dim() == 2:
        assert torch.equal(bits(H.download(H.upload(x.T, "cuda").T)), bits(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_the_host_half_of_a_staged_copy_stays_off_the_thread_pool(monkeypatch):
    copy_, host_to_host = torch.Tensor.copy_, []

    def spy(dst, src, *a, **k):
        if dst.device.type == src.device.type == "cpu":
            host_to_host.append(src.numel())
        return copy_(dst, src, *a, **k)
    x = torch.arange(H.PIECE // 2 + 7, dtype=torch.int32)              # two pieces and a tail
    monkeypatch.setattr(torch.Tensor, "copy_", spy)
    assert torch.equal(H.download(H.upload(x, "cuda")), x) and not host_to_host


def test_the_copies_of_a_test_take_the_staged_path_only_when_it_answers():
    from tests.card_copies import route

    class T(torch.Tensor):
        pass
    seen = []
    route(T, lambda x, dev: seen.append(str(dev)) or (torch.ones(1) if x.numel() > 2 else None))
    big, small = torch.zeros(3).as_subclass(T), torch.zeros(2).as_subclass(T)
    assert big.cpu().item() == 1 and big.cuda().item() == 1 and big.to("cpu").item() == 1 and big.to(torch.device("cpu")).item() == 1
    assert small.cpu().shape == (2,) and small.to("cpu").shape == (2,) and big.to(torch.float16).dtype == torch.float16 and big.to("cpu", torch.float16).shape == (3,)
    assert seen == ["cpu", "cuda", "cpu", "cpu", "cpu", "cpu"]
