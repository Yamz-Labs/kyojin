from kyojin_core.engine.prefix_cache import pick_source

IDS = list(range(100))


def test_longest_mark_wins_and_first_of_ties():
    marks = [(1, (list(range(40)), 0)), (2, (list(range(60)), 0)), (3, (list(range(60)), 0))]
    assert pick_source(IDS, marks, None, 16)[:3] == (2, marks[1][1], 60)


def test_mark_must_be_a_strict_prefix_of_ids_and_reach_pc_min():
    assert pick_source(IDS, [(1, (IDS, 0))], None, 16) is None                       # the whole prompt: nothing left to feed
    assert pick_source(IDS, [(1, (list(range(8)), 0))], None, 16) is None            # under pc_min
    assert pick_source(IDS, [(1, (list(range(30)) + [-1], 0))], None, 16) is None    # diverges inside the mark


def test_rows_only_when_no_mark_reaches_pc_min_and_cut_one_short_of_ids():
    called = []

    def rows():
        called.append(1)
        return [(7, IDS[:50] + [-1]), (8, list(IDS))]
    r = pick_source(IDS, [], rows, 16)
    assert r == (8, None, 99, list(IDS)) and called
    called.clear()
    assert pick_source(IDS, [(1, (list(range(40)), 0))], rows, 16)[0] == 1 and not called


def test_pick_rewindable_skips_a_session_whose_mark_is_past_the_cut():
    from kyojin_core.engine.prefix_cache import pick_rewindable
    sess = {1: {"pos": 100, "psnap": ([0] * 90, "s")}, 2: {"pos": 60}, 3: {"pos": 100, "psnap": ([0] * 90, "s"), "lead_snaps": [([0] * 40, "l")]}}
    cands = [(50, [1, []]), (40, [2, []])]
    assert pick_rewindable(cands, 200, sess.get) == [2, []]                # 1: mark 90 > cut 50, no lead snapshot
    assert pick_rewindable([(50, [3, []])], 200, sess.get) == [3, []]      # lead snapshot at 40 <= 50
    assert pick_rewindable([(50, [1, []]), (10, [9, []])], 200, sess.get) is None
