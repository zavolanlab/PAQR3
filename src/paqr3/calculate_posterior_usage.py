"""Posterior PAS usage blending for PAQR3."""

import logging

import pandas as pd  # type: ignore

logger = logging.getLogger(__name__)

def _share(df: pd.DataFrame, column: str) -> pd.Series:
    """Within-segment share of column (0 where the segment sums to 0)."""
    total = df.groupby("segment_id")[column].transform("sum")
    return (df[column] / total.where(total > 0)).fillna(0.0)


class CalculatePosteriorUsage:
    """Blend the atlas with the observed coverage drops into posterior usage.

    The within-segment usages are blended with observed weight w in [0, 1]:
    posterior_usage = w * observed_usage + (1 - w) * atlas_usage, the same
    weight in every segment.  posterior_rpm is then posterior_usage * the
    segment's observed_rpm (the segment's observed expression split by the
    posterior usage).

    Args:
        weight: Mixing weight w of the observed data.
    """

    def __init__(self, weight: float = 0.5) -> None:
        self.weight = weight

    def compute(self, usage_df: pd.DataFrame) -> pd.DataFrame:
        """Compute posterior relative usage.

        Args:
            usage_df: Per-PAS DataFrame with drop_cov, atlas_rpm,
                and segment_id columns. atlas_rpm must already be
                present (carried through from the segments TSV).

        Returns:
            Copy of usage_df with added columns observed_rpm,
            posterior_rpm, posterior_rel_usage, atlas_rel_usage.
        """
        df = usage_df.copy()

        total_drop = df["drop_cov"].sum()
        df["observed_rpm"] = (
            df["drop_cov"] / total_drop * 1e6 if total_drop > 0 else 0.0
        )
        df["atlas_rpm_filled"] = df["atlas_rpm"].fillna(0.0)
        df["atlas_rel_usage"] = _share(df, "atlas_rpm_filled")

        w = self.weight
        blended = w * _share(df, "drop_cov") + (1 - w) * df["atlas_rel_usage"]
        # Renormalise: a segment without drops or atlas RPM sums to < 1.
        df["posterior_rel_usage"] = blended
        df["posterior_rel_usage"] = _share(df, "posterior_rel_usage")
        df["posterior_rpm"] = df["posterior_rel_usage"] * (
            df.groupby("segment_id")["observed_rpm"].transform("sum")
        )

        return df.drop(columns="atlas_rpm_filled")
