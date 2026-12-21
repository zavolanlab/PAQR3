"""Shared fixtures: a small synthetic data set covering PAQR3's cases.

All genes are single-transcript, single-exon genes on chr1 unless noted;
they are >= 2 kb apart, so the 200 bp downstream extension never reaches a
neighbour. Coordinates below are 0-based half-open (the GTF is 1-based).

gene          strand  PAS (atlas RPM)                    coverage -> status
------------  ------  ---------------------------------  --------------------
gene_plus     +       pair_a 90 + pair_b 10 (100 bp       100/60/30/5 -> quantified;
                      apart, one cluster), distal 50       pair drop split 90:10
gene_minus    -       mirror image of gene_plus            80/50/20/3  -> quantified
gene_single   +       single_a 20.1 + single_b 40.2,       40 -> 5     -> quantified
                      book-ended: one PAS "single_b", RPM  (single PAS, no F-test)
                      60.300000000000004 (the segments
                      TSV must round-trip it exactly)
gene_rising   +       rising 30                            5 -> 40     -> no_drop
gene_zero     +       zero 30                              none        -> zero_coverage
gene_flat     +       flat_a 30, flat_b 30 (1 kb apart)    flat 20     -> below_f_threshold
gene_many     +       many_1..3 (500 bp apart)             80/60/40/10 -> too_many_pas
                                                           (with max_pas_count=2)
gene_multi    +       two transcripts (see below)                      -> two segments

gene_multi: tx1 = exons [40000, 41000) + [43000, 45000); tx2 = exons
[40000, 41000) + [41500, 42000), an alternative last exon inside tx1's
intron. Segments: EX [40000, 41000), IN [41000, 41500), IN [41500, 43000)
(tx2's 3' end is no boundary, so this one runs to tx1's next exon) and TE
[43000, 45200). PAS: multi_edge on the second IN segment's 5' edge
(dropped: no upstream sub-segment), multi_ale at tx2's 3' end (single PAS
of that segment), multi_te_a and multi_te_b in the TE segment.
"""

from pathlib import Path

import numpy as np
import pyBigWig
import pytest

CHROM_SIZE = 60_000

# gene_id, transcript_id, start, end (0-based), strand
GENES = [
    ("gene_plus", "gene_plus.1", 1000, 5000, "+"),
    ("gene_minus", "gene_minus.1", 10000, 14000, "-"),
    ("gene_single", "gene_single.1", 20000, 22000, "+"),
    ("gene_rising", "gene_rising.1", 24000, 26000, "+"),
    ("gene_zero", "gene_zero.1", 28000, 30000, "+"),
    ("gene_flat", "gene_flat.1", 32000, 35000, "+"),
    ("gene_many", "gene_many.1", 48000, 50000, "+"),
]
MULTI_EXONS = {
    "gene_multi.1": [(40000, 41000), (43000, 45000)],
    "gene_multi.2": [(40000, 41000), (41500, 42000)],
}

# name, start, end, rpm, strand
ATLAS = [
    ("plus_pair_a", 2000, 2001, 90.0, "+"),
    ("plus_pair_b", 2100, 2101, 10.0, "+"),
    ("plus_distal", 4000, 4001, 50.0, "+"),
    ("minus_pair_a", 12500, 12501, 90.0, "-"),
    ("minus_pair_b", 12400, 12401, 10.0, "-"),
    ("minus_distal", 10500, 10501, 50.0, "-"),
    ("single_a", 21000, 21005, 20.1, "+"),
    ("single_b", 21005, 21010, 40.2, "+"),
    ("rising", 25000, 25001, 30.0, "+"),
    ("zero", 29000, 29001, 30.0, "+"),
    ("flat_a", 33000, 33001, 30.0, "+"),
    ("flat_b", 34000, 34001, 30.0, "+"),
    ("multi_edge", 41500, 41501, 5.0, "+"),
    ("multi_ale", 42000, 42001, 40.0, "+"),
    ("multi_te_a", 44000, 44001, 60.0, "+"),
    ("multi_te_b", 45000, 45001, 20.0, "+"),
    ("many_1", 48500, 48501, 10.0, "+"),
    ("many_2", 49000, 49001, 10.0, "+"),
    ("many_3", 49500, 49501, 10.0, "+"),
]

# (start, end, mean coverage) per strand; zero elsewhere.
COVERAGE = {
    "+": [
        (1000, 2000, 100), (2000, 2100, 60), (2100, 4000, 30),
        (4000, 5200, 5),
        (20000, 21000, 40), (21000, 22200, 5),
        (24000, 25000, 5), (25000, 26200, 40),
        (32000, 35200, 20),
        (40000, 41000, 50), (41000, 41500, 2), (41500, 42000, 30),
        (42000, 43000, 3), (43000, 44000, 60), (44000, 45000, 25),
        (45000, 45200, 4),
        (48000, 48500, 80), (48500, 49000, 60), (49000, 49500, 40),
        (49500, 50200, 10),
    ],
    "-": [
        (12500, 14000, 80), (12400, 12500, 50), (10500, 12400, 20),
        (9800, 10500, 3),
    ],
}

# Expected status of every segment that contains a PAS (max_pas_count=2).
EXPECTED_STATUS = {
    "gene_plus:T001": "quantified",
    "gene_minus:T001": "quantified",
    "gene_single:T001": "quantified",
    "gene_rising:T001": "no_drop",
    "gene_zero:T001": "zero_coverage",
    "gene_flat:T001": "below_f_threshold",
    "gene_many:T001": "too_many_pas",
    "gene_multi:I002": "quantified",
    "gene_multi:T001": "quantified",
}


def _gtf_line(feature, start, end, strand, gene_id, tx_id=None):
    attrs = f'gene_id "{gene_id}";'
    if tx_id:
        attrs += f' transcript_id "{tx_id}";'
    return (
        f"chr1\tsynthetic\t{feature}\t{start + 1}\t{end}\t.\t{strand}\t.\t"
        f"{attrs}\n"
    )


def _write_bigwig(path: Path, steps, rng) -> None:
    values = np.zeros(CHROM_SIZE)
    for start, end, level in steps:
        values[start:end] = level + rng.normal(0, 2, end - start)
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([("chr1", CHROM_SIZE)])
    bw.addEntries(
        "chr1", 0, values=np.clip(values, 0, None).tolist(), span=1, step=1
    )
    bw.close()


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory) -> dict[str, str]:
    """Paths to the synthetic GTF, atlas, BigWigs and chrom sizes."""
    d = tmp_path_factory.mktemp("synthetic")
    lines = []
    for gene_id, tx_id, start, end, strand in GENES:
        lines.append(_gtf_line("gene", start, end, strand, gene_id))
        lines.append(_gtf_line("transcript", start, end, strand, gene_id, tx_id))
        lines.append(_gtf_line("exon", start, end, strand, gene_id, tx_id))
    lines.append(_gtf_line("gene", 40000, 45000, "+", "gene_multi"))
    for tx_id, exons in MULTI_EXONS.items():
        lines.append(
            _gtf_line("transcript", exons[0][0], exons[-1][1], "+",
                      "gene_multi", tx_id)
        )
        for start, end in exons:
            lines.append(
                _gtf_line("exon", start, end, "+", "gene_multi", tx_id)
            )
    (d / "synthetic.gtf").write_text("".join(lines))
    (d / "atlas.bed").write_text(
        "".join(
            f"chr1\t{s}\t{e}\t{name}\t{rpm}\t{strand}\n"
            for name, s, e, rpm, strand in ATLAS
        )
    )
    (d / "chrom.sizes").write_text(f"chr1\t{CHROM_SIZE}\n")
    rng = np.random.default_rng(0)
    _write_bigwig(d / "synth.plus.bw", COVERAGE["+"], rng)
    _write_bigwig(d / "synth.minus.bw", COVERAGE["-"], rng)
    return {
        "gtf": str(d / "synthetic.gtf"),
        "atlas": str(d / "atlas.bed"),
        "bw_pos": str(d / "synth.plus.bw"),
        "bw_neg": str(d / "synth.minus.bw"),
        "chrom_sizes": str(d / "chrom.sizes"),
    }
