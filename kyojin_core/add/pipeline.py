"""The `kyojin add` pipeline. Every external piece is an injectable hook so the steps run on tiny fakes.

Hooks (all optional except where the step needs them):
  fetch(repo, dest, revision, allow) -> local dir
  catalog: Catalog-like (required_blocks / available / build)       <- spec v2 / B1
  model_factory(graph, path, config) -> Runner                      <- engine under test (B1 + B3)
  reference_factory(path, fmt) -> Runner with .tokenize             <- default: transformers / llama.cpp
  autotune(graph, config) -> dict                                   <- kernel autotune (cached)
  serve(graph, path, config) -> (base_url, model_id, stop_fn)       <- start a lane for FULL CHECK
  fullcheck_run(cmd) -> summary dict                                <- default: subprocess harness
"""
import os
import time

from . import fullcheck, reference, source
from .catalog import check_blocks
from .errors import AddError, Skip
from .report import Report

STEPS = ["download", "config", "blocks", "build", "reference", "autotune", "full_check", "rivals"]


class Pipeline(object):
    def __init__(self, repo, out, catalog, fetch=None, model_factory=None, reference_factory=None,
                 autotune=None, serve=None, fullcheck_run=None, profile="quick", long_max=None,
                 rivals=None, ref_kind="auto", thresholds=None, prompts=None, gen_tokens=32,
                 dest=None, revision=None, harness=None):
        self.__dict__.update(locals())
        del self.__dict__["self"]
        self.rep = Report(repo)
        self.ctx = {}

    # each step returns (status, detail)
    def s_download(self):
        self.ctx["path"] = source.download(self.repo, self.dest, self.revision, fetch=self.fetch)
        self.ctx["format"] = source.detect_format(self.ctx["path"])
        return "ok", "%s (%s)" % (self.ctx["path"], self.ctx["format"])

    def s_config(self):
        self.ctx["config"] = source.read_config(self.ctx["path"], self.ctx["format"])
        return "ok", "model_type %s" % self.ctx["config"]["model_type"]

    def s_blocks(self):
        need = check_blocks(self.catalog, self.ctx["config"])
        return "ok", "needs %s" % ", ".join(sorted(need))

    def s_build(self):
        self.ctx["graph"] = self.catalog.build(self.ctx["config"])
        return "ok", "graph built"

    def s_reference(self):
        if self.model_factory is None:
            return "skipped", "no model_factory (engine not wired yet): correctness NOT verified"
        test = self.model_factory(self.ctx["graph"], self.ctx["path"], self.ctx["config"])
        if self.reference_factory:
            ref = self.reference_factory(self.ctx["path"], self.ctx["format"])
        else:
            ref = reference.make_reference(self.ctx["path"], self.ctx["format"], self.ref_kind)
        res = reference.compare(test, ref, ref.tokenize, self.prompts or reference.FIXED_PROMPTS,
                                self.gen_tokens, **(self.thresholds or {}))
        self.rep.data["reference"] = res
        return ("ok" if res["ok"] else "fail"), "KLD %.5f top-1 %.3f text %.2f" % (res["kld"], res["top1"], res["text_prefix"])

    def s_autotune(self):
        if self.autotune is None:
            return "skipped", "no autotune hook"
        r = self.autotune(self.ctx["graph"], self.ctx["config"])
        self.rep.data["autotune"] = r
        return "ok", "%s" % (r if not isinstance(r, dict) else "%d entries" % len(r))

    def s_full_check(self):
        if self.serve is None:
            return "skipped", "no serve hook: FULL CHECK not run"
        base, model, stop = self.serve(self.ctx["graph"], self.ctx["path"], self.ctx["config"])
        try:
            outd = os.path.join(self.out, "full_check")
            cmd = fullcheck.command(base, model, self.ctx["config"]["model_type"], outd, self.profile,
                                    self.long_max, harness=self.harness)
            summary = (self.fullcheck_run or fullcheck.launch)(cmd)
        finally:
            stop()
        v = fullcheck.verdict(summary)
        self.rep.data["full_check"] = v
        self.ctx["summary"] = summary
        return ("ok" if v["failed"] == 0 else "fail"), "%d checks, %d failed" % (v["checks"], v["failed"])

    def s_rivals(self):
        if not self.rivals or "summary" not in self.ctx:
            return "skipped", "no rivals or no FULL CHECK summary"
        self.rep.data["rivals"] = fullcheck.vs_rivals(fullcheck.measured_speeds(self.ctx["summary"]), self.rivals)
        return "ok", "%d rivals" % len(self.rivals)

    def run(self):
        for name in STEPS:
            t = time.time()
            try:
                status, detail = getattr(self, "s_" + name)()
            except Skip as e:
                status, detail = "skipped", str(e)
            except AddError as e:
                self.rep.add(name, "fail", time.time() - t, str(e))
                break
            except Exception as e:  # unexpected: still produce a report
                self.rep.add(name, "fail", time.time() - t, "%s: %s" % (type(e).__name__, e))
                break
            self.rep.add(name, status, time.time() - t, detail)
            if status == "fail" and name == "reference":
                break  # no point benchmarking a wrong model
        self.rep.write(self.out)
        return self.rep


def run_add(repo, out, catalog, **kw):
    return Pipeline(repo, out, catalog, **kw).run()
