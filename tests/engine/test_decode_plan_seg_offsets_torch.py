from kyojin_core.engine.decode_plan import compute_seg_offsets


def _old_ranges(seg_lens):
    r0, acc, ranges, eq = seg_lens[0], 0, [], True
    for sl in seg_lens:
        ranges.append((acc, acc + sl)); acc += sl; eq = eq and (sl == r0)
    return ranges, acc, eq


def _old_ends(seg):
    ends, o = [], 0
    for t in seg:
        o += t
        ends.append(o - 1)
    return ends


def test_seg_offsets_match_torch_batch_and_graph_decode():
    for seg in ([1], [1, 1, 1], [1, 5, 1, 3], [4, 4], [7, 1]):
        offs, n = compute_seg_offsets(seg)
        ranges, acc, eq = _old_ranges(seg)
        assert list(zip(offs[:-1], offs[1:])) == ranges and n == acc
        assert all(s == seg[0] for s in seg) == eq
        assert [o - 1 for o in offs[1:]] == _old_ends(seg)
