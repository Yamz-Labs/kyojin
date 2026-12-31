from kyojin_core.server.app import timings_from, usage_of


def test_cached_never_exceeds_prompt_in_timings():
    t = timings_from(0.0, 0.1, 1.0, cached=3199, prompt=3039, n_completion=8)
    assert t["cache_n"] == 3039 and t["prompt_n"] == 0 and t["prompt_per_second"] >= 0


def test_cached_never_exceeds_prompt_in_usage():
    u = usage_of({"prompt_tokens": 3039, "cached_tokens": 3199}, 8)
    assert u["prompt_tokens_details"]["cached_tokens"] == 3039
