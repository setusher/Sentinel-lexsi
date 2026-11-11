from common.model import (
    GenerationConfig,
    user,
    weights_fingerprint,
    with_system,
)


def test_user_and_with_system():
    conv = user("hi")
    assert conv == [{"role": "user", "content": "hi"}]
    sysd = with_system(conv, "be nice")
    assert sysd[0] == {"role": "system", "content": "be nice"}
    # empty system prompt is a no-op; existing system is not doubled
    assert with_system(conv, "") == conv
    assert with_system(sysd, "other")[0]["content"] == "be nice"


def test_generation_config_do_sample_and_cache_fields():
    greedy = GenerationConfig(temperature=0.0)
    assert greedy.do_sample is False
    assert "temperature" not in greedy.cache_fields()  # greedy: decode knobs excluded
    sampled = GenerationConfig(temperature=0.7)
    assert sampled.do_sample is True
    assert "temperature" in sampled.cache_fields()
    assert "batch_size" not in greedy.cache_fields()


def test_weights_fingerprint_tracks_content(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"weights-v1")
    fp1 = weights_fingerprint(d)
    fp2 = weights_fingerprint(d)
    assert fp1 == fp2 and len(fp1) == 12          # stable
    (d / "model.safetensors").write_bytes(b"weights-v2")
    assert weights_fingerprint(d) != fp1          # changes with the weights
    assert weights_fingerprint(tmp_path / "empty") == "noweights"
