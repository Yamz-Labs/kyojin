"""The lone-lane kind of the MLX wave (a K=1 wave): its one lane runs over engine.st by reference (no second stepper, prefix continuation kept).

The Wave (mlx_batch) is the one loop for K = 1 and K >= 2: admit / room / detach / close / handover / fail / tick are its own code. What a lone
lane does differently the Wave asks under `self.lone`: the prefix reuse over the live state and the full-prompt prefill, the spec STRATEGY
(engine/lone.LoneRun: its own draft policy, BreakEven / pipelined stretches) and the single-lane pipelined launch.
"""
from __future__ import annotations

from kyojin_core.engine.lane_ops import clear_vision


class _Solo:
    """a K=1 wave lane over engine.st (.nxt: its last token handed over, not yet fed; None while its prompt is read).
    Its state view (st, fed, fed_ns, tt, fresh) is the engine's live state: the same lane protocol as mlx_batch._Lane (lane_ops.reuse_prefix)."""

    st = property(lambda self: self.eng.st)
    fed = property(lambda self: self.eng.fed, lambda self, v: setattr(self.eng, "fed", v))
    fed_ns = property(lambda self: self.eng.fed_ns, lambda self, v: setattr(self.eng, "fed_ns", v))
    tt = property(lambda self: self.eng.tap_tail, lambda self, v: setattr(self.eng, "tap_tail", v))
    disk_pending = property(lambda self: self.eng.disk_pending, lambda self, v: setattr(self.eng, "disk_pending", v))

    coal, coal_marked, leads, marked = 0, True, (), True    # every mark of its prompt is a planned point (engine._feed_prompt)

    def __init__(self, eng, s, vx=None):
        self.eng, self.s, self.vx = eng, s, vx               # vx: the live executor (the image context of its request: lane_ops.set_lane_vision)
        self.nxt, self.off, self.dr, self.pk = None, 0, None, None
        self.mt = None                                       # drafter taps of the lane's rows in the last mixed forward (batch lanes only)
        self.handover = None                                 # promotion: the sampler lane 0 of its wave goes on with
        self.spec = None                                     # engine/lone.LoneRun: the speculative run
        self.plain_key = None                                # BreakEven's prior said plain for this request
        self.launch = self.pend = None                       # pipelined plain decode: the launcher, the step in flight

    def fresh(self):
        self.eng._reset()                                    # the empty state (fed [], tap tail None, current namespace)

    def release(self):
        if self.vx is not None:                              # the lane left: its image rows go with it
            clear_vision(self.vx)

    def park(self, idle):                                    # detach: the lane keeps engine.st (no pool)
        self.release()
