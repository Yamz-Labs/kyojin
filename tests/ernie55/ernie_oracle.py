"""Canned model outputs: the completion the ERNIE template itself writes after the prompt of a case (what a perfect model would generate)."""
from kyojin_core.chat import ernie_encoding as enc


def oracle_body(case, thinking=False, reasoning="Let me think about it."):
    """Completion text after the generation prompt (thinking off: after `<ernie:think></ernie:think>`; on: after `<ernie:think>`)."""
    exp = case["expect"]
    am = {"role": "assistant", "content": " ".join(exp.get("contains", [])) or ""}
    if exp["calls"]:
        am["tool_calls"] = [{"id": f"o{i}", "type": "function", "function": f} for i, f in enumerate(exp["calls"])]
    kw = {} if thinking else {"enable_thinking": False}
    full = enc.render_chat(case["messages"] + [am], tools=case["tools"], add_generation_prompt=False, **kw).text
    body = full[full.rfind("<|ernie:im_start|>assistant\n") + len("<|ernie:im_start|>assistant\n"):]
    prefix = enc.THINK + ("" if thinking else enc.THINK_END)
    assert body.startswith(enc.THINK), body[:40]
    body = body[len(enc.THINK) + (0 if thinking else len(enc.THINK_END)):] if not thinking else body[len(enc.THINK) + len(enc.THINK_END):]
    if thinking:
        body = reasoning + enc.THINK_END + body
    return body.rstrip("\n")
