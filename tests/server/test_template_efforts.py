"""A chat template may accept only some reasoning efforts: the request level is moved to one it renders, never a 400."""
from kyojin_core.chat.glm import Hy4Family

TEMPLATE = """{%- if reasoning_effort is defined and reasoning_effort not in ['no_think', 'high'] %}{{- raise_exception('bad') }}{%- endif %}
{%- for m in messages %}{{ m['content'] }}{%- endfor %}<think:x>"""


def test_levels_the_template_lacks_move_to_one_it_renders():
    fam = Hy4Family(None, ".", template=TEMPLATE)
    assert fam.efforts == ("no_think", "high")
    got = {e: fam.options({"reasoning_effort": e})["reasoning_effort"] for e in ("none", "minimal", "low", "medium", "high", "max")}
    assert got == {"none": "no_think", "minimal": "high", "low": "high", "medium": "high", "high": "high", "max": "high"}


def test_a_template_with_every_level_keeps_the_request():
    fam = Hy4Family(None, ".", template="{% for m in messages %}{{ m['content'] }}{% endfor %}<think:x>")
    assert fam.options({"reasoning_effort": "low"})["reasoning_effort"] == "low"
