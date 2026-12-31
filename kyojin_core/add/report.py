import json


class Report(object):
    def __init__(self, repo):
        self.repo = repo
        self.steps = []   # {name, status ok|fail|skipped, seconds, detail}
        self.data = {}

    def add(self, name, status, seconds, detail=""):
        self.steps.append({"name": name, "status": status, "seconds": round(seconds, 3), "detail": detail})

    @property
    def ok(self):
        return all(s["status"] != "fail" for s in self.steps)

    @property
    def verified(self):
        return self.ok and all(s["status"] == "ok" for s in self.steps if s["name"] in ("reference", "full_check"))

    def to_json(self):
        return {"repo": self.repo, "ok": self.ok, "verified": self.verified,
                "total_seconds": round(sum(s["seconds"] for s in self.steps), 3),
                "steps": self.steps, "data": self.data}

    def to_markdown(self):
        j = self.to_json()
        L = ["# kyojin add: %s" % self.repo, "",
             "result: **%s**, total %.1f s" % ("PASS" if j["verified"] else ("FAILED" if not j["ok"] else "INCOMPLETE (a step was skipped)"), j["total_seconds"]), "",
             "| step | status | seconds | detail |", "|---|---|---|---|"]
        for s in self.steps:
            L.append("| %s | %s | %.1f | %s |" % (s["name"], s["status"].upper(), s["seconds"], str(s["detail"]).replace("|", "/")[:200]))
        ref = self.data.get("reference")
        if ref:
            L += ["", "## Reference correctness", "KLD %.5f (max %s), top-1 %.3f (min %s), T=0 text prefix %.2f (min %s)" % (
                ref["kld"], ref["thresholds"]["max_kld"], ref["top1"], ref["thresholds"]["min_top1"],
                ref["text_prefix"], ref["thresholds"]["min_text_match"]), "",
                "| prompt | KLD | top-1 | text prefix | first diff |", "|---|---|---|---|---|"]
            for r in ref["rows"]:
                L.append("| %s | %.5f | %.3f | %.2f | %s |" % (r["prompt"].replace("\n", " ").replace("|", "/"), r["kld"], r["top1"], r["text_prefix"], r["text_first_diff"]))
        riv = self.data.get("rivals")
        if riv and riv.get("rows"):
            L += ["", "## Speed vs rivals (ours %.1f tok/s)" % riv["ours"], "| rival | tok/s | ours / rival |", "|---|---|---|"]
            for r in riv["rows"]:
                L.append("| %s | %s | %s |" % (r["rival"], r["tok_s"], "%.2fx" % r["ratio"] if r["ratio"] else "?"))
        elif riv:
            L += ["", "## Speed vs rivals", riv.get("note", "")]
        return "\n".join(L) + "\n"

    def write(self, outdir):
        import os
        os.makedirs(outdir, exist_ok=True)
        json.dump(self.to_json(), open(os.path.join(outdir, "add_report.json"), "w"), indent=1, default=str)
        open(os.path.join(outdir, "ADD_REPORT.md"), "w").write(self.to_markdown())
