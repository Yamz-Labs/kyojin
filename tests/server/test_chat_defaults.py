"""--default-reasoning-effort / --no-thinking (server/chat_defaults.py): a server default renders exactly the prompt of the same request
with the field set explicitly, for every chat family; a request's own field still wins; a value the family refuses stops the server."""
import argparse
import json
import os

import pytest

from kyojin_core.server.mlx_meta import Meta as _MetaBase
from kyojin_core.chat import registry
from kyojin_core.chat.glm import Hy4Family
from kyojin_core.chat.qwen import QwenFamily
from kyojin_core.server import chat_defaults as CD

HERE = os.path.dirname(__file__)
QWEN_T = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n"
          "{% else %}<think>\n{% if reasoning_effort is defined %}[effort {{ reasoning_effort }}]{% endif %}{% endif %}{% endif %}")
MSG = [{"role": "user", "content": "hi"}]


def fams():
    """family id -> factory(defaults) for the families constructible without a pack"""
    out = {"qwen": lambda d: QwenFamily(None, ".", template=QWEN_T, defaults=d),
           "glm": lambda d: registry.get_family("glm", model_dir=".", defaults=d),
           "ds41": lambda d: registry.get_family("ds41", model_dir=".", defaults=d),
           "ernie55": lambda d: registry.get_family("ernie55", model_dir=".", defaults=d)}
    oracle = os.path.join(HERE, "..", "contract", "data", "hy4_chat_oracle.json")
    if os.path.isfile(oracle):
        tpl = json.load(open(oracle))["template"]
        out["hy4"] = lambda d: Hy4Family(None, ".", tpl, d)
    return out


FAMS = fams()
EFFORT = {"qwen": "low", "glm": "low", "ds41": "max", "ernie55": "low", "hy4": "low"}


def args(*argv):
    ap = argparse.ArgumentParser()
    CD.add_args(ap)
    return ap.parse_args(list(argv))


def test_from_args():
    assert CD.from_args(args()) is None
    assert CD.from_args(args("--default-reasoning-effort", "low")) == {"reasoning_effort": "low"}
    assert CD.from_args(args("--default-reasoning-effort", "40")) == {"reasoning_effort": 40}
    assert CD.from_args(args("--no-thinking")) == {"enable_thinking": False, "thinking": False}


@pytest.mark.parametrize("fid", sorted(FAMS))
def test_default_effort_equals_explicit_request(fid):
    e = EFFORT[fid]
    served = FAMS[fid](CD.from_args(args("--default-reasoning-effort", e))).render({"messages": MSG}).prompt
    explicit = FAMS[fid](None).render({"messages": MSG, "reasoning_effort": e}).prompt
    plain = FAMS[fid](None).render({"messages": MSG}).prompt
    assert served == explicit
    assert served != plain or fid == "ernie55"                              # the default changes the prompt (ernie: effort is a sampling knob)


@pytest.mark.parametrize("fid", sorted(FAMS))
def test_no_thinking_equals_explicit_thinking_off(fid):
    served = FAMS[fid](CD.from_args(args("--no-thinking"))).render({"messages": MSG})
    key = "thinking" if fid in ("ds41", "glm") else "enable_thinking"
    explicit = FAMS[fid](None).render({"messages": MSG, key: False})
    on = FAMS[fid](None).render({"messages": MSG})
    assert served.prompt == explicit.prompt and served.prompt != on.prompt and not served.thinking_first


@pytest.mark.parametrize("fid", sorted(FAMS))
def test_request_still_wins(fid):
    f = FAMS[fid](CD.from_args(args("--no-thinking", "--default-reasoning-effort", EFFORT[fid])))
    key = "thinking" if fid in ("ds41", "glm") else "enable_thinking"
    asked = f.render({"messages": MSG, key: True}).prompt
    assert asked == FAMS[fid](None).render({"messages": MSG, key: True, "reasoning_effort": EFFORT[fid]}).prompt


@pytest.mark.skipif("hy4" not in FAMS, reason="hy4 oracle template missing")
def test_check_names_a_refused_effort():
    bad = {"reasoning_effort": "turbo"}
    msg = CD.check(FAMS["hy4"](bad), bad)
    assert msg and "turbo" in msg and "--default-reasoning-effort" in msg and "hy4" in msg
    assert CD.check(FAMS["hy4"]({"reasoning_effort": "low"}), {"reasoning_effort": "low"}) is None
    assert CD.check(FAMS["hy4"](None), None) is None


def test_main_passes_the_defaults_to_the_family(monkeypatch):
    """__main__ builds the family with the CLI defaults (stopped right after, before any pack is loaded)"""
    from kyojin_core.server import __main__ as M
    seen = {}

    class Stop(Exception):
        pass

    def fake_get_family(fid, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(registry, "get_family", fake_get_family)

    class Meta(_MetaBase):
        family, tokenizer, tok_dir, cfg, eos = "qwen", None, ".", {}, ()
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: Meta())
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "mlx", "--no-thinking", "--default-reasoning-effort", "low"])
    assert seen["defaults"] == {"reasoning_effort": "low", "enable_thinking": False, "thinking": False}


def test_main_torch_path_passes_the_defaults(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.graph_engine as GE
    seen = {}

    class Stop(Exception):
        pass

    def fake_get_family(fid, **kw):
        seen.update(kw)
        raise Stop

    class Pk:
        family, tokenizer, tok_dir, config, backend = "qwen", None, ".", {"raw": {}}, object()
    monkeypatch.setattr(registry, "get_family", fake_get_family)
    monkeypatch.setattr(GE, "load_pack", lambda *a, **k: Pk())
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "cpu", "--default-reasoning-effort", "high"])
    assert seen["defaults"] == {"reasoning_effort": "high"}


# ---- the automatic default: reasoning_effort=medium when the loaded template reads it

NO_EFFORT_T = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"


def _qwen(t):
    return lambda d: QwenFamily(None, ".", template=t, defaults=d)


def test_auto_default_applies_when_the_template_reads_the_kwarg():
    mk = _qwen(QWEN_T)
    fam, info = CD.apply_auto(args(), mk(None), None, mk)
    assert info == {"reasoning_effort": "medium", "source": "auto"}
    assert fam.render({"messages": MSG}).prompt == mk(None).render({"messages": MSG, "reasoning_effort": "medium"}).prompt
    assert "[effort medium]" in fam.render({"messages": MSG}).prompt
    assert "[effort low]" in fam.render({"messages": MSG, "reasoning_effort": "low"}).prompt          # a request still wins


def test_auto_default_skips_a_template_without_the_kwarg():
    mk = _qwen(NO_EFFORT_T)
    base = mk(None)
    fam, info = CD.apply_auto(args(), base, None, mk)
    assert fam is base and info == {"reasoning_effort": None, "source": "template-ignores-it"}
    assert not CD.accepts_effort(base) and CD.accepts_effort(mk(None)) is False
    assert CD.accepts_effort(_qwen(QWEN_T)(None))


def test_cli_overrides_the_auto_default_and_unset_turns_it_off():
    mk = _qwen(QWEN_T)
    a = args("--default-reasoning-effort", "low")
    fam, info = CD.apply_auto(a, mk(CD.from_args(a)), CD.from_args(a), mk)
    assert info == {"reasoning_effort": "low", "source": "flag"} and "[effort low]" in fam.render({"messages": MSG}).prompt
    a = args("--default-reasoning-effort", "unset")
    assert CD.from_args(a) is None
    fam, info = CD.apply_auto(a, mk(None), None, mk)
    assert info == {"reasoning_effort": None, "source": "unset"} and "[effort" not in fam.render({"messages": MSG}).prompt
    a = args("--default-reasoning-effort", "none")
    assert CD.from_args(a) == {"reasoning_effort": "none"} and CD.apply_auto(a, mk(None), CD.from_args(a), mk)[1]["source"] == "flag"


@pytest.mark.parametrize("fid", sorted(FAMS))
def test_auto_default_is_generic_across_families(fid):
    """every family: the auto default equals the explicit request, or is skipped when the family ignores the kwarg (no model name in the rule)"""
    fam, info = CD.apply_auto(args(), FAMS[fid](None), None, FAMS[fid])
    explicit = FAMS[fid](None).render({"messages": MSG, "reasoning_effort": "medium"}).prompt
    if info["source"] == "auto":
        assert fam.render({"messages": MSG}).prompt == explicit
    else:
        assert info["source"] == "template-ignores-it" and explicit == FAMS[fid](None).render({"messages": MSG}).prompt


def test_health_exposes_the_resolved_default():
    from kyojin_core.server import http as H
    import inspect
    assert '"chat_defaults": app.chat_info' in inspect.getsource(H)


def test_matrix_bench_report_captures_it(monkeypatch):
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
    import matrix_bench as MB
    src = open(MB.__file__).read()
    assert 'KYOJIN_DEFAULT_REASONING_EFFORT' in src and 'get("chat_defaults")' in src


# ---- real main() wiring of the automatic default (both device paths) and the real q27 template

def _wiring(monkeypatch, template):
    """get_family: the 1st call (CLI defaults) returns a real family; the 2nd (the auto default rebuild) is recorded and stops main()"""
    calls = []

    class Stop(Exception):
        pass

    def fake_get_family(fid, **kw):
        calls.append((fid, kw))
        if len(calls) == 1:
            return QwenFamily(None, ".", template=template, defaults=kw.get("defaults"))
        raise Stop
    monkeypatch.setattr(registry, "get_family", fake_get_family)
    return calls, Stop


def test_main_mlx_rebuilds_the_family_with_the_auto_default(monkeypatch):
    from kyojin_core.server import __main__ as M
    calls, Stop = _wiring(monkeypatch, QWEN_T)

    class Meta(_MetaBase):
        family, tokenizer, tok_dir, cfg, eos = "qwen", None, ".", {}, ()
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: Meta())
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "mlx"])
    assert len(calls) == 2 and calls[1][1]["defaults"] == {"reasoning_effort": "medium"} and calls[1][0] == "qwen"


def test_main_torch_rebuilds_the_family_with_the_auto_default(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.graph_engine as GE
    calls, Stop = _wiring(monkeypatch, QWEN_T)

    class Pk:
        family, tokenizer, tok_dir, config, backend = "qwen", None, ".", {"raw": {}}, object()
    monkeypatch.setattr(GE, "load_pack", lambda *a, **k: Pk())
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "cpu"])
    assert len(calls) == 2 and calls[1][1]["defaults"] == {"reasoning_effort": "medium"}


def test_main_does_not_rebuild_when_the_cli_sets_the_effort(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.graph_engine as GE
    calls, Stop = _wiring(monkeypatch, QWEN_T)

    class Pk:
        family, tokenizer, tok_dir, config, backend = "qwen", None, ".", {"raw": {}}, object()
    monkeypatch.setattr(GE, "load_pack", lambda *a, **k: Pk())
    try:
        M.main(["--model", ".", "--device", "cpu", "--default-reasoning-effort", "low"])
    except BaseException:                                                  # noqa: BLE001  (runs on into the engine build, which this stub cannot do)
        pass
    assert len(calls) == 1 and calls[0][1]["defaults"] == {"reasoning_effort": "low"}


def test_real_q27_template_reads_the_kwarg():
    t = open(os.path.join(HERE, "..", "contract", "data", "q27_chat_template.jinja")).read()
    fam = QwenFamily(None, ".", template=t, defaults=None)
    assert CD.accepts_effort(fam)
    served, info = CD.apply_auto(args(), fam, None, lambda d: QwenFamily(None, ".", template=t, defaults=d))
    assert info["source"] == "auto"
    assert served.render({"messages": MSG}).prompt == fam.render({"messages": MSG, "reasoning_effort": "medium"}).prompt
