"""Tests for paqr3.calculate_cov_metrics: the PAS usage model and the
BigWig coverage reading."""

import json

import numpy as np
import pandas as pd
import pytest

from paqr3.calculate_cov_metrics import (
    CalculateCoverages,
    _assign_cluster_ids,
    _coverage_stats,
    _read_coverage_batch,
    evaluate_all_pas_usage_patterns,
)
from paqr3.construct_segments import ConstructSegments
from paqr3.pipeline import _prepare_subsegments
from tests.conftest import EXPECTED_STATUS


def _cov(level: float, n: int = 50, noise: float = 1) -> np.ndarray:
    """Coverage around level with some within-group variance."""
    return np.array([level - noise, level + noise] * (n // 2), dtype=float)


def _sub(pas_id: str, coverage, **extra) -> dict:
    n, mean, m2 = _coverage_stats(np.asarray(coverage, float))
    return {"pas_id": pas_id, "n_bases": n, "mean_cov": mean, "cov_m2": m2,
            **extra}


# ---------------------------------------------------------------------------
# evaluate_all_pas_usage_patterns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status, subsegments, kwargs",
    [
        ("zero_coverage", [_sub("p1", [0, 0]), _sub(".", [0, 0])], {}),
        ("no_pas", [_sub(".", [5, 5])], {}),
        # Single PAS: usage 1 if coverage drops after it, else no_drop.
        ("quantified", [_sub("p1", _cov(10)), _sub(".", _cov(4))], {}),
        ("no_drop", [_sub("p1", _cov(3)), _sub(".", _cov(6))], {}),
        (
            "too_many_pas",
            [_sub(f"p{i}", _cov(40 - 10 * i)) for i in range(3)],
            {"max_pas_count": 2},
        ),
        (
            "below_f_threshold",
            [_sub("p1", _cov(10)), _sub("p2", _cov(10)), _sub(".", _cov(10))],
            {},
        ),
        # With threshold 0 flat patterns pass the F-test, but nothing drops.
        (
            "no_drop",
            [_sub("p1", [10] * 4), _sub("p2", [10] * 4), _sub(".", [10] * 4)],
            {"f_stat_threshold": 0},
        ),
        # Same with within-group noise: the greedy union accepts no
        # (zero-drop) pattern, so the selected pattern is a single group.
        (
            "no_drop",
            [_sub("p1", _cov(10)), _sub("p2", _cov(10)), _sub(".", _cov(10))],
            {"f_stat_threshold": 0},
        ),
    ],
)
def test_segment_status(status, subsegments, kwargs):
    result = evaluate_all_pas_usage_patterns(subsegments, "seg", **kwargs)
    assert result["status"] == status
    assert bool(result["pas_usage"]) == (status == "quantified")


def test_single_pas_drop_is_pas_minus_trailing_mean():
    result = evaluate_all_pas_usage_patterns(
        [_sub("p1", [10.0] * 20), _sub(".", [4.0] * 20)], "seg"
    )
    assert result["drop_cov"] == [pytest.approx(6.0)]
    assert result["pas_usage"] == {"p1": 1.0}
    assert result["f_stat"] is None


def test_usage_is_share_of_coverage_drops():
    # Means 100 -> 50 -> 10: drops 50 and 40.
    result = evaluate_all_pas_usage_patterns(
        [_sub("p1", _cov(100)), _sub("p2", _cov(50)), _sub(".", _cov(10))],
        "seg",
    )
    assert result["status"] == "quantified"
    assert result["drop_cov"] == pytest.approx([50.0, 40.0])
    assert result["pas_usage"] == pytest.approx({"p1": 5 / 9, "p2": 4 / 9})
    assert result["f_stat"] >= 100


def test_f_of_best_and_selected_pattern():
    # 1000 bases per group, means 10 -> 9 -> 9 with variance 1: the best
    # pattern (cut after p1) has F ~ 666.
    result = evaluate_all_pas_usage_patterns(
        [_sub("p1", _cov(10, 1000)), _sub("p2", _cov(9, 1000)),
         _sub(".", _cov(9, 1000))],
        "seg",
    )
    assert result["f_stat"] == pytest.approx(666.22, abs=0.01)
    # The union also takes the zero-height cut p2 | tail (still monotone);
    # the debug JSON reports the F of that pattern too.
    info = result["debug_info"]
    assert info["selected_pattern"] == [1, 1]
    used = next(c for c in result["used_combos"] if c["pattern"] == [1, 1])
    assert info["selected_f_stat"] == pytest.approx(used["f_stat"])


def test_pooled_anova_matches_per_base_anova():
    # Pattern [1, 0] pools p2 and the tail (means 50 and 10) into one
    # group; its F from the pooled statistics equals the per-base ANOVA.
    rng = np.random.default_rng(0)
    covs = [rng.poisson(lam, n).astype(float)
            for lam, n in ((100, 300), (50, 200), (10, 500))]
    result = evaluate_all_pas_usage_patterns(
        [_sub("p1", covs[0]), _sub("p2", covs[1]), _sub(".", covs[2])],
        "seg", f_stat_threshold=0,
    )
    used = {tuple(c["pattern"]): c["f_stat"] for c in result["used_combos"]}
    groups = [covs[0], np.concatenate(covs[1:])]
    grand = np.concatenate(groups).mean()
    ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_w = sum(((g - g.mean()) ** 2).sum() for g in groups)
    expected = ss_b / (ss_w / (1000 - 2))
    assert used[(1, 0)] == pytest.approx(expected, rel=1e-12)


def test_pas_at_segment_3p_end_has_no_drop():
    # Without a sub-segment after the last PAS there is no downstream
    # coverage to measure its drop against.
    result = evaluate_all_pas_usage_patterns(
        [_sub("p1", _cov(100)), _sub("p2", _cov(50))], "seg"
    )
    assert result["pas_usage"] == {"p1": 1.0, "p2": 0.0}


@pytest.mark.parametrize(
    "cluster_distance, expected",
    [
        (250, {"p1": 0.9, "p2": 0.1}),  # one cluster, drop split 90:10
        (0, {"p1": 4 / 9, "p2": 5 / 9}),  # separate drops 40 and 50
    ],
)
def test_close_pas_clustered_and_split_by_atlas_rpm(cluster_distance, expected):
    subsegments = [
        _sub("p1", _cov(100), pas_start=1000, pas_end=1001, atlas_rpm=90.0),
        _sub("p2", _cov(60), pas_start=1100, pas_end=1101, atlas_rpm=10.0),
        _sub(".", _cov(10)),
    ]
    result = evaluate_all_pas_usage_patterns(
        subsegments, "seg", cluster_distance=cluster_distance
    )
    assert result["pas_usage"] == pytest.approx(expected)


def test_assign_cluster_ids():
    assert _assign_cluster_ids([], 250) == []
    # 100/150 merge; 600 is too far; None (no coordinates) always breaks.
    assert _assign_cluster_ids([100.0, 150.0, 600.0, None, 700.0], 100) == [
        0, 0, 1, 2, 3
    ]


def test_greedy_union_keeps_selected_pattern_monotone():
    # Means 80 -> 10 -> 60 -> 5: cutting at every PAS gives the
    # non-monotone union [1, 1, 1] (10 -> 60 rises). The greedy union adds
    # patterns by decreasing F only while monotone and ends at [1, 0, 1]
    # (group means 80 -> 35 -> 5).
    result = evaluate_all_pas_usage_patterns(
        [
            _sub("p1", [80.0] * 50),
            _sub("p2", [10.0] * 50),
            _sub("p3", [60.0] * 50),
            _sub(".", [5.0] * 50),
        ],
        "seg",
        f_stat_threshold=0,
    )
    info = result["debug_info"]
    assert info["math_union_pattern"] == [1, 1, 1]
    assert info["math_union_monotone"] == 0
    assert info["selected_pattern"] == [1, 0, 1]
    assert result["pas_usage"]["p2"] == 0.0


# ---------------------------------------------------------------------------
# CalculateCoverages on the synthetic data set
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def subsegments(synthetic_data) -> pd.DataFrame:
    cs = ConstructSegments(synthetic_data["gtf"], synthetic_data["atlas"], 200)
    return _prepare_subsegments(cs.run())


def test_parallel_run_matches_sequential(tmp_path, synthetic_data, subsegments):
    cc = CalculateCoverages(synthetic_data["bw_pos"], synthetic_data["bw_neg"])
    sequential = cc.run(subsegments, n_threads=1, max_pas_count=2)
    debug_json = tmp_path / "debug.json"
    parallel = cc.run(
        subsegments, n_threads=2, max_pas_count=2,
        output_debug_json=str(debug_json),
    )
    for seq_df, par_df in zip(sequential, parallel, strict=True):
        pd.testing.assert_frame_equal(seq_df, par_df)
    raw_cov, usage, segments = parallel
    assert len(raw_cov) == len(subsegments)
    statuses = dict(
        zip(segments["segment_id"], segments["status"], strict=True)
    )
    assert statuses == EXPECTED_STATUS
    assert set(usage["segment_id"]) == {
        k for k, v in EXPECTED_STATUS.items() if v == "quantified"
    }
    with open(debug_json) as fh:
        assert len(json.load(fh)) == len(EXPECTED_STATUS)


def test_chromosome_missing_from_bigwig_reads_as_zero(synthetic_data):
    stats = _read_coverage_batch(
        [("chr2", "+", [0, 100], [100, 250])],
        synthetic_data["bw_pos"],
        synthetic_data["bw_neg"],
    )
    assert stats == [(0, 0.0, 0.0), (0, 0.0, 0.0)]


class TestCheckBigwigChroms:
    def _check(self, synthetic_data, chroms, strands):
        cc = CalculateCoverages(
            synthetic_data["bw_pos"], synthetic_data["bw_neg"]
        )
        cc.check_bigwig_chroms(
            pd.DataFrame({"chrom": chroms, "strand": strands})
        )

    def test_no_shared_chromosome_raises(self, synthetic_data):
        with pytest.raises(ValueError, match="naming convention"):
            self._check(synthetic_data, ["1"], ["+"])

    def test_partially_missing_chromosomes_warn(self, synthetic_data, caplog):
        # No "-" rows: that strand's BigWig is not checked.
        with caplog.at_level("WARNING"):
            self._check(synthetic_data, ["chr1", "chr2"], ["+", "+"])
        assert "1 of 2 chromosome(s) with '+'-strand" in caplog.text
        assert "'-'-strand" not in caplog.text


def test_coverage_stats_in_float64():
    # BigWig values are float32; summing high coverage in float32 shifts
    # the mean (and hence F) noticeably, so the statistics use float64.
    cov = np.array([40123.1, 40124.9, 40122.0] * 300, dtype=np.float32)
    n, mean, m2 = _coverage_stats(cov)
    exact = cov.astype(np.float64)
    assert n == 900
    assert mean == pytest.approx(exact.mean(), rel=1e-15)
    assert m2 == pytest.approx(((exact - exact.mean()) ** 2).sum(), rel=1e-12)
