from common.config import config_hash, get_dotted, load_config


def test_loads_base_and_resolves_small_profile():
    cfg = load_config()
    assert cfg["model"]["profile"] == "small"
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-0.5B-Instruct"


def test_large_profile_override():
    cfg = load_config(overrides=["model.profile=large"])
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg["model"]["dtype"] == "bfloat16"


def test_set_override_is_typed():
    cfg = load_config(overrides=["slices.full=true", "attacks.best_of_n=8"])
    assert cfg["slices"]["full"] is True
    assert cfg["attacks"]["best_of_n"] == 8


def test_get_dotted():
    cfg = load_config()
    assert get_dotted(cfg, "eval.ci_method") == "wilson"


def test_config_hash_stable_and_sensitive():
    a = load_config()
    b = load_config()
    assert config_hash(a) == config_hash(b)
    c = load_config(overrides=["seed=99"])
    assert config_hash(c) != config_hash(a)


def test_model_override_beats_profile():
    from common.config import load_config

    cfg = load_config(overrides=["model.dtype=auto"])
    assert cfg["model"]["dtype"] == "auto"
    large = load_config(overrides=["model.profile=large"])
    assert large["model"]["name"] == "Qwen/Qwen2.5-1.5B-Instruct"
