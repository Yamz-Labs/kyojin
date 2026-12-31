# SPDX-License-Identifier: MIT
"""graph/side_queue: which steps go to the second queue, their order, what is held to the join. No array library."""
from types import SimpleNamespace as NS

from kyojin_core.graph import side_queue as Q


def step(name, block, ins, outs, state=""):
    return NS(id=name, block=block, ins=tuple(ins.split()), outs=tuple(outs.split()), state=state)


def layer(i, routed_reads):
    """a layer whose routed experts read `routed_reads`: "sc" = a read made before the mixer, "f" = the shared expert's own input"""
    t = f"{i}."
    return [step(t + "rin", "stream_read", f"S{i}", t + "x"), step(t + "rsc", "stream_read", f"S{i}", t + "sc"),
            step(t + "mix", "gdn", t + "x", t + "o", state=f"rec{i}"), step(t + "w", "stream_write", f"S{i} {t}o", t + "S"),
            step(t + "rf", "stream_read", t + "S", t + "f"), step(t + "route", "moe_route", t + routed_reads, f"{t}sel {t}w"),
            step(t + "experts", "moe_latent", f"{t}{routed_reads} {t}sel {t}w", t + "re"), step(t + "shared", "dense_mlp", t + "f", t + "sh"),
            step(t + "sum", "add", f"{t}re {t}sh", t + "u"), step(t + "w2", "stream_write", f"{t}S {t}u", f"S{i + 1}")]


def names(p):
    return [[s.id for s in p.steps[a:b]] for a, b, _ in p.chains]


def check_order(steps, p):
    assert sorted(s.id for s in steps) == sorted(s.id for s in p.steps)
    made = {"S0"}
    for s in p.steps:
        assert set(s.ins) <= made, s.id
        made |= set(s.outs)


def test_experts_go_beside_the_mixer_and_the_shared_expert():
    steps = layer(0, "sc") + layer(1, "sc")
    p = Q.plan(steps)
    check_order(steps, p)
    assert names(p) == [["0.rsc", "0.route", "0.experts"], ["1.rsc", "1.route", "1.experts"]]
    a, b, j = p.chains[0]
    assert [s.id for s in p.steps[b:j]] == ["0.rin", "0.mix", "0.w", "0.rf", "0.shared"] and p.steps[j].id == "0.sum"


def test_same_input_only_the_shared_expert_is_beside():
    steps = layer(0, "f")
    p = Q.plan(steps)
    check_order(steps, p)
    a, b, j = p.chains[0]
    assert [s.id for s in p.steps[a:b]] == ["0.route", "0.experts"] and [s.id for s in p.steps[b:j]] == ["0.shared"]


def test_nothing_beside_or_refused():
    alone = [s for s in layer(0, "f") if s.block != "dense_mlp"]
    alone[-2] = step("0.sum", "add", "0.re 0.f", "0.u")
    assert Q.plan(alone) is None
    assert Q.plan(layer(0, "sc"), ok=lambda s: s.block != "gdn") is None
    assert Q.plan(layer(0, "sc")[:3]) is None


def test_what_a_chain_reads_is_held_to_the_join():
    p = Q.plan(layer(0, "sc"))
    a, b, j = p.chains[0]
    last = p.last_readers()
    assert last["0.sc"] == j - 1 and last["0.re"] == j
    assert last["0.x"] == b + 1                                             # read by the mixer alone: freed behind it


def test_walk_switches_the_queues_in_order():
    log = []
    q = NS(enter=lambda: log.append("enter"), leave=lambda: log.append("leave"), join=lambda: log.append("join"))
    p = Q.plan(layer(0, "sc"))
    for _, s in Q.walk(p.steps, p, q):
        log.append(s.id)
    assert log == ["enter", "0.rsc", "0.route", "0.experts", "leave", "0.rin", "0.mix", "0.w", "0.rf", "0.shared", "join", "0.sum", "0.w2"]
    assert [s for _, s in Q.walk(p.steps, None, q)] == p.steps


def test_run_frees_behind_the_last_reader():
    p, vals, seen = Q.plan(layer(0, "sc")), {"S0": 0}, {}
    q = NS(enter=lambda: None, leave=lambda: None, join=lambda: None)

    def one(s, v):
        seen[s.id] = set(v)
        v.update(dict.fromkeys(s.outs, s.id))
    Q.run(p, q, vals, one, keep={"S1"})
    assert vals == {"S1": "0.w2"}
    assert "0.sc" in seen["0.shared"] and "0.sc" not in seen["0.sum"] and "0.x" not in seen["0.w"]


def test_the_plan_of_a_deep_stack_reads_each_step_list_a_bounded_number_of_times():
    """a deep model where nothing can run beside (the shared expert behind the routed experts' up projection): the search follows readers and makers, it does not
    scan the whole list for every step (1.4 s for 939 nodes, at every new plan)"""
    reads = [0]

    class Step:
        def __init__(self, name, block, ins, outs):
            self.id, self.block, self._ins, self.outs, self.state = name, block, tuple(ins.split()), tuple(outs.split()), ""

        @property
        def ins(self):
            reads[0] += 1
            return self._ins

    steps = []
    for i in range(64):
        t = f"{i}."
        steps += [Step(t + "route", "moe_route", f"x{i}", t + "sel"), Step(t + "experts", "moe_experts", t + "sel", t + "lat"),
                  Step(t + "up", "linear", t + "lat", t + "r"), Step(t + "shared", "dense_mlp", f"x{i}", t + "sh"), Step(t + "sum", "add", f"{t}r {t}sh", f"x{i + 1}")]
    assert Q.plan(steps) is None
    assert reads[0] <= 4 * len(steps), reads[0]
