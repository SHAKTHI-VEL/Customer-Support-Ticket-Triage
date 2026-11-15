import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("compare_canary", Path(__file__).parents[2] / "scripts/rollout/compare_canary.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)


def test_percentile_nearest_rank():
    assert compare.percentile(list(range(1, 101)), 0.95) == 95
    assert compare.percentile([7.0], 0.95) == 7.0


def test_wilson_interval_narrows_with_more_samples():
    small = compare.wilson_interval(9, 10)
    large = compare.wilson_interval(900, 1000)
    assert (small[1] - small[0]) > (large[1] - large[0])
    assert 0.0 <= small[0] <= 0.9 <= small[1] <= 1.0


def test_wilson_interval_handles_zero_samples():
    assert compare.wilson_interval(0, 0) == (0.0, 0.0)


def test_render_reports_share_and_errors():
    stats = {
        "v3": {"requests": 90, "correct": 81, "errors": 0, "latencies_ms": [10.0] * 90},
        "v6": {"requests": 10, "correct": 8, "errors": 1, "latencies_ms": [20.0] * 10},
    }
    text = compare.render(stats)
    assert "90.0%" in text and "10.0%" in text and "10.0%" in text
    assert "v6" in text
