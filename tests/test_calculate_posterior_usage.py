"""Tests for paqr3.calculate_posterior_usage."""

import pandas as pd
import pytest

from paqr3.calculate_posterior_usage import CalculatePosteriorUsage


def _usage_df() -> pd.DataFrame:
    # Two segments; drops sum to 100, so observed_rpm = drop * 1e4.
    return pd.DataFrame(
        {
            "segment_id": ["s1", "s1", "s2"],
            "drop_cov": [30.0, 10.0, 60.0],
            "atlas_rpm": [20.0, 60.0, float("nan")],
        }
    )


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_posterior_rpm_blends_observed_and_atlas(weight):
    usage_df = _usage_df()
    out = CalculatePosteriorUsage(weight).compute(usage_df)
    observed = [3e5, 1e5, 6e5]
    atlas = [20.0, 60.0, 0.0]  # missing atlas RPM counts as 0
    assert out["observed_rpm"].tolist() == pytest.approx(observed)
    assert out["posterior_rpm"].tolist() == pytest.approx(
        [weight * o + (1 - weight) * a for o, a in zip(observed, atlas, strict=True)]
    )
    assert "observed_rpm" not in usage_df  # input left unchanged


def test_relative_usages_normalised_within_segment():
    out = CalculatePosteriorUsage(0.5).compute(_usage_df())
    assert out["atlas_rel_usage"].tolist() == pytest.approx([0.25, 0.75, 0.0])
    assert out.groupby("segment_id")["posterior_rel_usage"].sum().tolist() == (
        pytest.approx([1.0, 1.0])
    )


def test_no_drop_and_no_atlas_gives_zero_usage():
    df = pd.DataFrame(
        {"segment_id": ["s1"], "drop_cov": [0.0], "atlas_rpm": [0.0]}
    )
    out = CalculatePosteriorUsage(0.5).compute(df)
    assert out.loc[0, ["observed_rpm", "posterior_rel_usage"]].tolist() == [
        0.0, 0.0
    ]
