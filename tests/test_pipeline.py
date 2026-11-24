"""End-to-end tests of paqr3.pipeline on the synthetic data set."""

import contextlib
import json
import shutil
from unittest.mock import patch

import pandas as pd
import pyBigWig
import pytest

from paqr3.pipeline import (
    PAQR3,
    _resolve_emit,
    _write_bigwig,
    read_segments_tsv,
)
from tests.conftest import EXPECTED_STATUS

TABLES = ("segment", "subsegment", "pas")
QUANTIFIED_PAS = {
    "plus_pair_a", "plus_pair_b", "plus_distal",
    "minus_pair_a", "minus_pair_b", "minus_distal",
    "single_b", "multi_ale", "multi_te_a", "multi_te_b",
}


def _paqr3(data, out_dir, **kwargs) -> PAQR3:
    kwargs.setdefault("max_pas_count", 2)  # makes gene_many "too_many_pas"
    kwargs.setdefault("use_gzip", False)
    return PAQR3(
        annotation_file=data["gtf"],
        pas_atlas_file=data["atlas"],
        coverage_bw_pos=data["bw_pos"],
        coverage_bw_neg=data["bw_neg"],
        output_dir=str(out_dir),
        downstream_exon_extension=200,
        **kwargs,
    )


def _read(results_dir, sample, table, ext=".tsv") -> pd.DataFrame:
    return pd.read_csv(
        results_dir / f"{sample}_{table}_results{ext}", sep="\t"
    )


@pytest.fixture(scope="module")
def split_dir(tmp_path_factory, synthetic_data):
    """Output directory of `segment` + `quant`."""
    out = tmp_path_factory.mktemp("split")
    paqr3 = _paqr3(synthetic_data, out)
    paqr3.run_quant(paqr3.run_segment(), sample_name="s")
    return out


@pytest.fixture(scope="module")
def segments_tsv(split_dir) -> str:
    return str(split_dir / "output_segments.tsv")


@pytest.fixture(scope="module")
def results(tmp_path_factory, synthetic_data, split_dir):
    """Result tables of `segment` + `quant` ("split") and `full`."""
    full_dir = tmp_path_factory.mktemp("full")
    _paqr3(synthetic_data, full_dir).run_full(sample_name="s")
    return {
        mode: {t: _read(d / "s_results", "s", t) for t in TABLES}
        for mode, d in (("split", split_dir), ("full", full_dir))
    }


# ---------------------------------------------------------------------------
# Result tables
# ---------------------------------------------------------------------------


class TestResults:
    @pytest.mark.parametrize("table", TABLES)
    def test_full_matches_segment_plus_quant(self, results, table):
        pd.testing.assert_frame_equal(
            results["split"][table], results["full"][table]
        )

    def test_segment_status(self, results):
        seg = results["split"]["segment"].set_index("segment_id")
        assert seg["status"].to_dict() == EXPECTED_STATUS
        # An F-statistic exists only for quantified multi-PAS segments.
        has_f = seg.index[seg["f_stat"].notna()]
        assert set(has_f) == {
            "gene_plus:T001", "gene_minus:T001", "gene_multi:T001"
        }
        assert (seg.loc[has_f, "f_stat"] >= 100).all()
        # eta² accompanies every F-statistic and is a fraction of variance.
        assert seg["eta_sq"].notna().equals(seg["f_stat"].notna())
        assert seg.loc[has_f, "eta_sq"].between(0, 1).all()

    def test_only_quantified_segments_report_pas(self, results):
        # multi_edge sits on its segment's 5' edge; single_a was combined
        # with the book-ended single_b.
        assert set(results["split"]["pas"]["pas_id"]) == QUANTIFIED_PAS

    def test_book_ended_atlas_sites_combined(self, results):
        sub = results["split"]["subsegment"].set_index("pas_id")
        assert sub.loc["single_b", "atlas_rpm"] == pytest.approx(60.0)
        pas = results["split"]["pas"].set_index("pas_id")
        assert tuple(pas.loc["single_b", ["start", "end"]]) == (21000, 21010)

    @pytest.mark.parametrize("prefix", ["plus", "minus"])
    def test_cluster_drop_split_by_atlas_rpm(self, results, prefix):
        usage = results["split"]["pas"].set_index("pas_id")["observed_usage"]
        a, b = usage[f"{prefix}_pair_a"], usage[f"{prefix}_pair_b"]
        assert a / (a + b) == pytest.approx(0.9)

    @pytest.mark.parametrize(
        "column", ["observed_usage", "atlas_usage", "posterior_usage"]
    )
    def test_usages_sum_to_one_per_segment(self, results, column):
        pas = results["split"]["pas"]
        segment = pas["subsegment_id"].str.rsplit(":", n=1).str[0]
        sums = pas.groupby(segment)[column].sum().to_numpy()
        assert sums == pytest.approx(1.0)

    def test_posterior_is_equal_blend_of_observed_and_atlas(self, results):
        # Default: usage blend with weight 0.5.
        pas = results["split"]["pas"]
        blend = 0.5 * pas["observed_usage"] + 0.5 * pas["atlas_usage"]
        assert pas["posterior_usage"].to_numpy() == pytest.approx(
            blend.to_numpy()
        )
        # posterior_rpm splits each segment's observed RPM.
        sub = results["split"]["subsegment"].dropna(subset=["observed_rpm"])
        assert sub["observed_rpm"].sum() == pytest.approx(1e6)
        assert sub["posterior_rpm"].sum() == pytest.approx(1e6)

    def test_rpm_blend(self, tmp_path, synthetic_data, segments_tsv):
        _paqr3(
            synthetic_data, tmp_path, posterior_blend="rpm",
            posterior_usage_weight=0.25,
        ).run_quant(segments_tsv, sample_name="s")
        sub = _read(tmp_path / "s_results", "s", "subsegment").dropna(
            subset=["observed_rpm"]
        )
        blend = 0.25 * sub["observed_rpm"] + 0.75 * sub["atlas_rpm"]
        assert sub["posterior_rpm"].to_numpy() == pytest.approx(
            blend.to_numpy()
        )

    def test_coordinates(self, results):
        pas = results["split"]["pas"].set_index("pas_id")
        assert pas["start"].dtype == "int64"
        assert pas["end"].dtype == "int64"
        assert tuple(pas.loc["minus_pair_a", ["strand", "start"]]) == (
            "-", 12500
        )
        seg = results["split"]["segment"].set_index("segment_id")
        assert tuple(seg.loc["gene_plus:T001", ["start", "end"]]) == (
            1000, 5200
        )


# ---------------------------------------------------------------------------
# Output files and options
# ---------------------------------------------------------------------------


class TestOutputs:
    @pytest.mark.parametrize("use_pigz", [True, False])
    def test_gzip_output(
        self, tmp_path, synthetic_data, segments_tsv, results, use_pigz
    ):
        assert shutil.which("pigz"), "pigz is part of the dev environment"
        no_pigz = patch("paqr3.pipeline.shutil.which", return_value=None)
        with contextlib.nullcontext() if use_pigz else no_pigz:
            _paqr3(synthetic_data, tmp_path, use_gzip=True).run_quant(
                segments_tsv, sample_name="s"
            )
        for table in TABLES:
            df = _read(tmp_path / "s_results", "s", table, ext=".tsv.gz")
            pd.testing.assert_frame_equal(df, results["split"][table])

    def test_sample_name_from_bigwig_stem(
        self, tmp_path, synthetic_data, segments_tsv
    ):
        _paqr3(synthetic_data, tmp_path).run_quant(segments_tsv)
        assert (tmp_path / "synth_results" / "synth_pas_results.tsv").exists()

    def test_mismatched_bigwig_stems_raise(self, tmp_path, synthetic_data):
        paqr3 = _paqr3(synthetic_data, tmp_path)
        paqr3.coverage_bw_neg = "other.minus.bw"
        with pytest.raises(ValueError, match="same sample name"):
            paqr3.run_full()

    def test_old_segments_tsv_raises(
        self, tmp_path, synthetic_data, segments_tsv
    ):
        old = tmp_path / "old.tsv"
        read_segments_tsv(segments_tsv).drop(
            columns=["pas_start", "pas_end"]
        ).to_csv(old, sep="\t", index=False)
        with pytest.raises(ValueError, match="pas_start, pas_end"):
            _paqr3(synthetic_data, tmp_path).run_quant(
                str(old), sample_name="s"
            )

    def test_emit_all_writes_strand_bigwigs(
        self, tmp_path, synthetic_data, segments_tsv, results
    ):
        paqr3 = _paqr3(
            synthetic_data, tmp_path, emit=["all"],
            chr_sizes_file=synthetic_data["chrom_sizes"],
        )
        paqr3.run_quant(segments_tsv, sample_name="s")
        out = tmp_path / "s_results"
        for suffix in (
            "mean_cov", "observed_usage", "observed_rpm", "posterior_usage",
            "posterior_rpm", "atlas_usage", "atlas_rpm",
        ):
            for strand in ("pos", "neg"):
                assert (out / f"s_{suffix}.{strand}.bw").exists()
        # BigWig values match the PAS table at the PAS coordinates.
        pas = results["split"]["pas"].set_index("pas_id")
        bw = pyBigWig.open(str(out / "s_observed_usage.pos.bw"))
        value = bw.values("chr1", 2000, 2001)[0]
        bw.close()
        assert value == pytest.approx(
            pas.loc["plus_pair_a", "observed_usage"], rel=1e-6
        )

    def test_emit_debug(self, tmp_path, synthetic_data):
        paqr3 = _paqr3(
            synthetic_data, tmp_path, emit=["debug"],
            chr_sizes_file=synthetic_data["chrom_sizes"],
        )
        paqr3.run_full(sample_name="s")
        out = tmp_path / "s_results"
        with open(out / "s_debug.json") as fh:
            debug = {row["segment_id"]: row["status"] for row in json.load(fh)}
        assert debug == EXPECTED_STATUS
        for kind in ("genes", "segments", "subsegments", "pas"):
            assert (out / f"s_debug_{kind}.bed").stat().st_size > 0
        assert (out / "s_mean_cov.pos.bw").exists()

    def test_segment_debug_beds(self, tmp_path, synthetic_data):
        _paqr3(synthetic_data, tmp_path, emit=["debug"]).run_segment()
        pas_bed = pd.read_csv(
            tmp_path / "output_segments_debug_pas.bed", sep="\t", header=None
        )
        # 19 atlas entries -> 18 PAS (single_a combined with single_b);
        # multi_edge has no upstream sub-segment -> 17 PAS in segments.
        assert len(pas_bed) == 17


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "emit, expected",
    [
        (None, set()),
        (["mean_cov"], {"mean_cov"}),
        (["all"], {"mean_cov", "observed", "posterior", "atlas"}),
        (
            ["debug"],
            {"mean_cov", "observed", "posterior", "atlas", "debug",
             "debug_json"},
        ),
    ],
)
def test_resolve_emit(emit, expected):
    assert _resolve_emit(emit) == expected


def test_write_bigwig_skips_overlaps_and_out_of_bounds(tmp_path, caplog):
    df = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1", "chr2"],
            "start": [0, 5, 20, 0],
            "end": [10, 15, 200, 10],
            "v": [1.0, 2.0, 3.0, 4.0],
        }
    )
    path = tmp_path / "x.bw"
    with caplog.at_level("WARNING"):
        _write_bigwig(df, "v", {"chr1": 100}, str(path))
    # chr2 is not in the chrom sizes; [5, 15) overlaps; [20, 200) is
    # past the chromosome end.
    assert "2 overlapping or out-of-bounds intervals skipped" in caplog.text
    bw = pyBigWig.open(str(path))
    assert bw.intervals("chr1") == ((0, 10, 1.0),)
    bw.close()


def test_write_bigwig_without_data_writes_nothing(tmp_path):
    df = pd.DataFrame(
        {"chrom": ["chr1"], "start": [0], "end": [10], "v": [float("nan")]}
    )
    _write_bigwig(df, "v", {"chr1": 100}, str(tmp_path / "x.bw"))
    assert not (tmp_path / "x.bw").exists()
