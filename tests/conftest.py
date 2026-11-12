"""Shared pytest fixtures for PAQR3 tests."""

from pathlib import Path

import pytest

# Root of the repository (one level above this file's parent).
_REPO_ROOT = Path(__file__).parent.parent
_DATA_DIR = _REPO_ROOT / "tests" / "files"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Path to the tests/data directory with small test files."""
    return _DATA_DIR


@pytest.fixture(scope="session")
def test_gtf(data_dir: Path) -> str:
    """Path to the small test GTF annotation file."""
    return str(data_dir / "new_pas_quant_test.gtf")


@pytest.fixture(scope="session")
def test_atlas(data_dir: Path) -> str:
    """Path to the small test PAS atlas BED file."""
    return str(data_dir / "atlas_test.bed")


@pytest.fixture(scope="session")
def test_bw_pos(data_dir: Path) -> str:
    """Path to the positive-strand test BigWig file."""
    return str(data_dir / "test_data.positive.bw")


@pytest.fixture(scope="session")
def test_bw_neg(data_dir: Path) -> str:
    """Path to the negative-strand test BigWig file."""
    return str(data_dir / "test_data.negative.bw")


# ---------------------------------------------------------------------------
# Synthetic multi-PAS data set
# ---------------------------------------------------------------------------
#
# Two single-exon genes on chr1 (one per strand).  Each gets one TE segment
# containing a pair of PAS 100 bp apart (one cluster at the default
# --cluster-distance of 250 bp) and one distal PAS, with step-wise coverage
# that drops after every PAS, plus Gaussian noise so the ANOVA has
# within-group variance.  Atlas RPMs inside each pair are 90:10, so the
# pair's drop must be split 0.9/0.1 when clustering is active.
#
# 0-based half-open coordinates; the GTF below is 1-based.

SYNTH_CHROM_SIZE = 20_000
SYNTH_PAS = [
    # name, start, end, rpm, strand
    ("plus_pair_a", 2000, 2001, 90.0, "+"),
    ("plus_pair_b", 2100, 2101, 10.0, "+"),
    ("plus_distal", 4000, 4001, 50.0, "+"),
    ("minus_pair_a", 12500, 12501, 90.0, "-"),
    ("minus_pair_b", 12400, 12401, 10.0, "-"),
    ("minus_distal", 10500, 10501, 50.0, "-"),
]
# (start, end, mean coverage) steps per strand.
SYNTH_COVERAGE = {
    "+": [(1000, 2000, 100), (2000, 2100, 60), (2100, 4000, 30),
          (4000, 5200, 5)],
    "-": [(12500, 14000, 80), (12400, 12500, 50), (10500, 12400, 20),
          (9800, 10500, 3)],
}


def _write_synthetic_bigwig(path: Path, steps, rng) -> None:
    import numpy as np
    import pyBigWig

    values = np.zeros(SYNTH_CHROM_SIZE)
    for start, end, level in steps:
        values[start:end] = level + rng.normal(0, 2, end - start)
    values = np.clip(values, 0, None)
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([("chr1", SYNTH_CHROM_SIZE)])
    bw.addEntries("chr1", 0, values=values.tolist(), span=1, step=1)
    bw.close()


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory) -> dict[str, str]:
    """Paths to a small synthetic GTF, atlas, BigWigs and chrom sizes."""
    import numpy as np

    d = tmp_path_factory.mktemp("synthetic")
    attrs = 'gene_id "{g}"; transcript_id "{g}.1";'
    gtf_lines = []
    for gene, start, end, strand in (
        ("gene_plus", 1001, 5000, "+"),
        ("gene_minus", 10001, 14000, "-"),
    ):
        for feature in ("gene", "transcript", "exon"):
            a = attrs.format(g=gene)
            if feature == "gene":
                a = f'gene_id "{gene}";'
            gtf_lines.append(
                f"chr1\tsynthetic\t{feature}\t{start}\t{end}\t.\t{strand}\t.\t{a}"
            )
    (d / "synthetic.gtf").write_text("\n".join(gtf_lines) + "\n")
    (d / "synthetic_atlas.bed").write_text(
        "".join(
            f"chr1\t{s}\t{e}\t{name}\t{rpm}\t{strand}\n"
            for name, s, e, rpm, strand in SYNTH_PAS
        )
    )
    (d / "chrom.sizes").write_text(f"chr1\t{SYNTH_CHROM_SIZE}\n")
    rng = np.random.default_rng(0)
    _write_synthetic_bigwig(d / "synth.plus.bw", SYNTH_COVERAGE["+"], rng)
    _write_synthetic_bigwig(d / "synth.minus.bw", SYNTH_COVERAGE["-"], rng)
    return {
        "gtf": str(d / "synthetic.gtf"),
        "atlas": str(d / "synthetic_atlas.bed"),
        "bw_pos": str(d / "synth.plus.bw"),
        "bw_neg": str(d / "synth.minus.bw"),
        "chrom_sizes": str(d / "chrom.sizes"),
    }
