"""Weight-format predicates, written once (the literal format strings of the engine glue live here, not in each backend)."""
RAW_PAIR_FMTS = ("nvfp4", "q8_0")      # gate_up / down raw-quant pair served by the fused SiTU prefill


def is_fmt(w, *kinds) -> bool:
    return w is not None and getattr(w, "fmt", None) in kinds


def is_exl3(w) -> bool:
    return is_fmt(w, "exl3")


def all_exl3(*ws) -> bool:
    """every weight is an EXL3 weight (gate / up / down triples)"""
    return all(is_exl3(w) for w in ws)


def raw_pair(gu, dn) -> bool:
    """gate_up and down are the same raw-quant format (nvfp4 / q8_0)"""
    f = getattr(gu, "fmt", None)
    return f in RAW_PAIR_FMTS and getattr(dn, "fmt", None) == f
