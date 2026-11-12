"""Tests for paqr3.calculate_gene_level_usages."""

import pandas as pd
import pytest

from paqr3.calculate_gene_level_usages import CalculateGeneLevelUsage


def test_usage_normalised_over_all_segments_of_a_gene():
    posterior = pd.DataFrame(
        {
            "gene_id": ["g1", "g1", "g1", "g2", "g3"],
            "subsegment_id": ["g1:T1:1", "g1:T1:2", "g1:A1:1", "g2:T1:1",
                              "g3:T1:1"],
            "posterior_rpm": [30.0, 10.0, 60.0, 5.0, 0.0],
        }
    )
    out = CalculateGeneLevelUsage(posterior).compute()
    assert list(out.columns) == ["subsegment_id", "gene_level_usage"]
    # g1's three PAS span two segments; g3 has no posterior RPM at all.
    assert out["gene_level_usage"].tolist() == pytest.approx(
        [0.3, 0.1, 0.6, 1.0, 0.0]
    )
