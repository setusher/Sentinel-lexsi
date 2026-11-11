import os

from common.colab import colab_badge, detect_device, in_colab, setup


def test_in_colab_false_locally():
    assert in_colab() is False


def test_detect_device_returns_known():
    assert detect_device() in {"cpu", "cuda"}


def test_setup_returns_info_and_caps_threads():
    info = setup(seed=7, cpu_threads=4)
    assert info["seed"] == 7 and info["in_colab"] is False
    assert info["device"] in {"cpu", "cuda"}
    if info["device"] == "cpu":
        assert os.environ.get("OMP_NUM_THREADS") == "4"


def test_colab_badge_links_to_notebook():
    badge = colab_badge("01_data_curatorkit.ipynb")
    assert "colab-badge.svg" in badge and "01_data_curatorkit.ipynb" in badge
    assert "setusher/Sentinel-lexsi" in badge
