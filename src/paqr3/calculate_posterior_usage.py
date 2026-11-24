"""Posterior PAS usage blending for PAQR3."""

import logging

import pandas as pd  # type: ignore

logger = logging.getLogger(__name__)

POSTERIOR_BLENDS = ("rpm", "usage")


def _share(df: pd.DataFrame, column: str) -> pd.Series:
    """Within-segment share of column (0 where the segment sums to 0)."""
    total = df.groupby("segment_id")[column].transform("sum")
    return (df[column] / total.where(total > 0)).fillna(0.0)


class CalculatePosteriorUsage:
    """Blend the atlas with the observed coverage drops into posterior usage.

    Two blends, both with observed weight w in [0, 1]:

    - "rpm":   posterior_rpm = w * observed_rpm + (1 - w) * atlas_rpm,
               then normalised within each segment.  observed_rpm is
               scaled to 1e6 over the sample and atlas_rpm is on the atlas
               scale, so the effective within-segment weight of the data
               grows with the gene's expression.
    - "usage": posterior_usage = w * observed_usage + (1 - w) * atlas_usage,
               the same weight in every segment.  posterior_rpm is then
               posterior_usage * the segment's observed_rpm (the segment's
               observed expression split by the posterior usage).

    Args:
        weight: Mixing weight w of the observed data.
        blend: "usage" (default) or "rpm".
    """

    def __init__(self, weight: float = 0.5, blend: str = "usage") -> None:
        if blend not in POSTERIOR_BLENDS:
            raise ValueError(f"blend must be one of {POSTERIOR_BLENDS}")
        self.weight = weight
        self.blend = blend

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
        if self.blend == "rpm":
            df["posterior_rpm"] = (
                w * df["observed_rpm"] + (1 - w) * df["atlas_rpm_filled"]
            )
            df["posterior_rel_usage"] = _share(df, "posterior_rpm")
        else:
            blended = (
                w * _share(df, "drop_cov") + (1 - w) * df["atlas_rel_usage"]
            )
            # Renormalise: a segment without drops or atlas RPM sums to < 1.
            df["posterior_rel_usage"] = blended
            df["posterior_rel_usage"] = _share(df, "posterior_rel_usage")
            df["posterior_rpm"] = df["posterior_rel_usage"] * (
                df.groupby("segment_id")["observed_rpm"].transform("sum")
            )

        return df.drop(columns="atlas_rpm_filled")
