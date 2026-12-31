from kyojin_core.weights.ids.traits import serving


def test_batch_env_is_a_trait_not_a_model_check():
    assert serving("mistral_large5").get("batch_env") == "KYOJIN_WIDE_BATCH"
    assert "batch_env" not in serving("qwen3_5")
