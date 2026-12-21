"""Tests for paqr3.construct_segments: GTF parsing, segmentation rules,
PAS atlas handling and the segments table."""

import gzip

import pandas as pd
import pytest

from paqr3.construct_segments import (
    SEGMENTS_TSV_COLUMNS,
    ConstructSegments,
)
from paqr3.models import Gene, Region, Transcript
from paqr3.pipeline import read_segments_tsv

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_gene(
    gene_id: str,
    transcripts_exons: list[list[tuple[int, int]]],
    strand: str = "+",
    chrom: str = "chr1",
) -> Gene:
    """Build a Gene with one transcript per list of exon intervals."""
    gene = Gene(gene_id)
    for ti, exons in enumerate(transcripts_exons):
        tx = Transcript(f"{gene_id}_tx{ti + 1}", strand)
        for start, end in exons:
            tx.add_region(Region("exon", chrom, start, end, strand))
        gene.add_transcript(tx)
    return gene


def _segment(*genes: Gene, ext: int = 200) -> ConstructSegments:
    """Run extension, intron definition and segmentation on genes."""
    cs = ConstructSegments("", "", ext)
    cs.genes = {g.gene_id: g for g in genes}
    cs.extend_gene_coordinates()
    cs.extend_exon_downstream()
    cs.define_exons_introns()
    cs.construct_segments()
    return cs


def _origins(gene: Gene) -> dict[tuple[int, int], str]:
    return {
        (s.start, s.end): s.attributes["segment_origin"]
        for s in gene.segments
    }


def _write_gtf(path, start: int, end: int, strand: str) -> str:
    """One single-exon gene "g" (0-based half-open start/end)."""
    attrs = {
        "gene": 'gene_id "g";',
        "transcript": 'gene_id "g"; transcript_id "t";',
        "exon": 'gene_id "g"; transcript_id "t";',
    }
    path.write_text("".join(
        f"chr1\tt\t{f}\t{start + 1}\t{end}\t.\t{strand}\t.\t{a}\n"
        for f, a in attrs.items()
    ))
    return str(path)


def _write_bed(path, rows: list) -> str:
    path.write_text("".join("\t".join(map(str, r)) + "\n" for r in rows))
    return str(path)


# ---------------------------------------------------------------------------
# GTF parsing and gene extension
# ---------------------------------------------------------------------------


def test_parse_gtf_drops_orphans_and_empty_features():
    rows = [
        ("gene", "g1", None, 101, 500),
        ("transcript", "g1", "t1", 101, 500),
        ("exon", "g1", "t1", 101, 200),
        ("transcript", "g1", "t_no_exon", 101, 500),
        ("gene", "g_no_tx", None, 1001, 2000),
        ("transcript", "g_missing", "t_orphan", 101, 500),
        ("exon", "g1", "t_missing", 101, 200),
    ]
    gtf = pd.DataFrame(
        [
            {"seqname": "chr1", "source": "s", "feature": f, "start": s,
             "end": e, "score": ".", "strand": "+", "gene_id": g,
             "transcript_id": t or ""}
            for f, g, t, s, e in rows
        ]
    )
    genes = ConstructSegments("", "", 0).parse_gtf_to_genes(gtf)
    assert list(genes) == ["g1"]
    assert list(genes["g1"].transcripts) == ["t1"]
    exon = genes["g1"].transcripts["t1"].regions[0]
    assert (exon.start, exon.end) == (100, 200)  # 0-based half-open


@pytest.mark.parametrize("strand", ["+", "-"])
def test_extension_stops_at_downstream_neighbour(strand):
    # The neighbour is 100 bp away (< 200 bp extension): the extended gene
    # ends exactly where the neighbour begins. On "-", gene a extends
    # towards the chromosome start and is clamped at 0.
    a = _make_gene("a", [[(0, 1000)]], strand)
    b = _make_gene("b", [[(1100, 2000)]], strand)
    _segment(a, b)
    if strand == "+":
        assert (a.attributes["end"], b.attributes["end"]) == (1100, 2200)
    else:
        assert (a.attributes["start"], b.attributes["start"]) == (0, 1000)


def test_overlapping_gene_does_not_cap_extension():
    # g1 overlaps g2's 3' end, so it is not a downstream neighbour of g2.
    g1 = _make_gene("g1", [[(1000, 2000)]], "-")
    g2 = _make_gene("g2", [[(1800, 3000)]], "-")
    _segment(g1, g2)
    assert g2.attributes["start"] == 1600


# ---------------------------------------------------------------------------
# Segmentation rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strand", ["+", "-"])
def test_introns_and_terminal_exon(strand):
    gene = _make_gene("g", [[(1000, 1500), (1700, 2000), (2500, 3000)]], strand)
    _segment(gene, ext=0)
    regions = gene.transcripts["g_tx1"].regions
    introns = [(r.start, r.end) for r in regions if r.region_type == "intron"]
    assert introns == [(1500, 1700), (2000, 2500)]
    terminal = [
        (r.start, r.end) for r in regions
        if r.attributes.get("is_terminal_exon")
    ]
    assert terminal == ([(2500, 3000)] if strand == "+" else [(1000, 1500)])


@pytest.mark.parametrize("strand", ["+", "-"])
def test_segments_tile_gene_in_transcript_order(strand):
    gene = _make_gene("g", [[(1000, 1500), (1700, 2000)]], strand)
    _segment(gene)
    segments = [(s.start, s.end) for s in gene.segments]
    expected = (
        [(1000, 1500), (1500, 1700), (1700, 2200)]
        if strand == "+"
        else [(1700, 2000), (1500, 1700), (800, 1500)]
    )
    assert segments == expected
    assert [s.attributes["segment_number"] for s in gene.segments] == [1, 2, 3]
    assert [s.attributes["segment_origin"] for s in gene.segments] == [
        "EX", "IN", "TE"
    ]


def test_single_exon_gene_is_one_te_segment():
    gene = _make_gene("g", [[(1000, 2000)]])
    _segment(gene)
    assert _origins(gene) == {(1000, 2200): "TE"}


def test_nested_exon_without_intron_stays_one_te():
    gene = _make_gene("g", [[(1000, 2000)], [(1400, 1500)]])
    _segment(gene, ext=0)
    assert _origins(gene) == {(1000, 2000): "TE"}


def test_retained_intron_is_intronic():
    # tx3 reads through tx1/tx2's intron 1100-1300 and ends inside the
    # anchor: 1100-1300 is IN, the shared first exon EX, one TE segment.
    gene = _make_gene(
        "g",
        [
            [(1000, 1100), (1300, 1400)],
            [(1000, 1100), (1300, 1400)],
            [(1000, 1350)],
        ],
    )
    _segment(gene, ext=0)
    assert _origins(gene) == {
        (1000, 1100): "EX", (1100, 1300): "IN", (1300, 1400): "TE"
    }


def test_intron_inside_anchor_does_not_split_te():
    # ADSL-like: tx2 splices out 600-900 inside tx1's long terminal exon.
    gene = _make_gene(
        "g",
        [[(100, 200), (500, 1500)], [(100, 200), (500, 600), (900, 1000)]],
    )
    _segment(gene, ext=0)
    assert _origins(gene) == {
        (100, 200): "EX", (200, 500): "IN", (500, 1500): "TE"
    }


def test_retained_intron_te_ending_inside_anchor_minus():
    # ATP5F1E-like (- strand): tx2's terminal exon retains tx1's intron and
    # ends inside tx1's anchor; it must not widen the TE segment.
    gene = _make_gene(
        "g",
        [[(100, 1000), (1500, 1600)], [(900, 1600), (2000, 2100)]],
        strand="-",
    )
    _segment(gene, ext=0)
    origins = _origins(gene)
    assert origins[(100, 1000)] == "TE"
    assert origins[(1000, 1500)] == "IN"
    assert origins[(1500, 1600)] == "EX"
    assert list(origins.values()).count("TE") == 1


def test_upstream_terminal_exon_end_is_not_a_boundary():
    # CTSZ-like: tx2 ends at 750 inside tx1's intron 600-1000. No cut at
    # 750: the whole intron is one IN segment, so tx2's PAS shares it with
    # the drop after it.
    gene = _make_gene(
        "g",
        [[(100, 200), (500, 600), (1000, 2000)], [(100, 200), (500, 750)]],
    )
    _segment(gene, ext=0)
    origins = _origins(gene)
    assert origins[(600, 1000)] == "IN"
    assert not any(750 in coords for coords in origins)
    assert origins[(1000, 2000)] == "TE"


def test_skipped_exon_is_intronic():
    # tx2 skips tx1's middle exon 500-600: it is intronic for tx2, so IN;
    # only the exons shared by every transcript touching them are EX.
    gene = _make_gene(
        "g",
        [[(100, 200), (500, 600), (1000, 2000)], [(100, 200), (1000, 2000)]],
    )
    _segment(gene, ext=0)
    assert _origins(gene) == {
        (100, 200): "EX",
        (200, 500): "IN",
        (500, 600): "IN",
        (600, 1000): "IN",
        (1000, 2000): "TE",
    }


def test_anchor_requires_exact_three_prime_end():
    # tx2's short last exon ends 30 bp past tx1's long one: it alone is
    # the anchor.
    gene = _make_gene(
        "g",
        [[(100, 200), (1000, 2000)], [(100, 200), (1200, 1300), (1900, 2030)]],
    )
    _segment(gene, ext=0)
    assert [k for k, v in _origins(gene).items() if v == "TE"] == [
        (1900, 2030)
    ]


def test_anchor_uses_unextended_three_prime_end():
    # BHLHE23-like (- strand): g2's transcripts end at 1000 and 1050;
    # capping at g1 (ends 900) makes both extended exons start at 900, but
    # only tx1 reaches the annotated 3' end, so the TE ends at 2000.
    g1 = _make_gene("g1", [[(100, 900)]], strand="-")
    g2 = _make_gene("g2", [[(1000, 2000)], [(1050, 2070)]], strand="-")
    _segment(g1, g2)
    assert _origins(g2) == {(900, 2000): "TE", (2000, 2070): "EX"}


# ---------------------------------------------------------------------------
# PAS atlas
# ---------------------------------------------------------------------------


def _atlas(tmp_path, rows) -> pd.DataFrame:
    cs = ConstructSegments("", _write_bed(tmp_path / "atlas.bed", rows), 0)
    cs.process_pas_atlas()
    return cs.pas_df


def test_atlas_sites_kept_apart_by_gap_or_strand(tmp_path):
    pas = _atlas(tmp_path, [
        ["chr1", 1000, 1005, "a", 40.0, "+"],
        ["chr1", 1006, 1012, "b", 60.0, "+"],  # 1 bp gap
        ["chr1", 1000, 1005, "c", 10.0, "-"],
    ])
    assert pas["rep_cs"].tolist() == ["a", "b", "c"]
    assert pas["pas_id"].tolist() == [1, 2, 3]


@pytest.mark.parametrize("second_start", [1005, 1003])  # touching, overlap
def test_touching_or_overlapping_sites_combined(tmp_path, caplog, second_start):
    with caplog.at_level("WARNING"):
        pas = _atlas(tmp_path, [
            ["chr1", 1000, 1005, "low", 20.0, "+"],
            ["chr1", second_start, 1012, "high", 80.0, "+"],
        ])
    assert len(pas) == 1
    row = pas.iloc[0]
    assert (row["start"], row["end"], row["rep_cs"]) == (1000, 1012, "high")
    assert row["atlas_rpm"] == pytest.approx(100.0)  # summed
    assert "1 PAS were formed from overlapping or book-ended" in caplog.text


def test_atlas_defaults_and_header_lines(tmp_path, caplog):
    bed = tmp_path / "atlas.bed"
    bed.write_text(
        "# comment\ntrack name=atlas\nbrowser position chr1:1-100\n"
        "chr1\t100\t110\t.\tNA\t+\n"  # no name, non-numeric score
        "chr1\t300\t310\n"  # BED3
    )
    cs = ConstructSegments("", str(bed), 0)
    with caplog.at_level("WARNING"):
        cs.process_pas_atlas()
    assert cs.pas_df["rep_cs"].tolist() == ["chr1:105:+", "chr1:305:."]
    assert cs.pas_df["atlas_rpm"].tolist() == [0.0, 0.0]
    assert "2 PAS atlas entries have a missing or non-numeric score" in (
        caplog.text
    )


def test_annotation_and_atlas_without_shared_chromosome(tmp_path):
    gtf = _write_gtf(tmp_path / "g.gtf", 1000, 5000, "+")
    bed = _write_bed(tmp_path / "a.bed", [["1", 2000, 2001, "p", 1.0, "+"]])
    with pytest.raises(ValueError, match="No chromosome name is shared"):
        ConstructSegments(gtf, bed, 0).run()


# ---------------------------------------------------------------------------
# Sub-segments and the segments table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strand, edge, inner, upstream",
    [
        ("+", (1000, 1001), (2000, 2001), (1001, 2000)),
        ("-", (4999, 5000), (3000, 3001), (3001, 4999)),
    ],
)
def test_pas_on_segment_5p_edge_is_dropped(tmp_path, strand, edge, inner, upstream):
    gtf = _write_gtf(tmp_path / "g.gtf", 1000, 5000, strand)
    bed = _write_bed(tmp_path / "a.bed", [
        ["chr1", *edge, "edge", 10.0, strand],
        ["chr1", *inner, "inner", 10.0, strand],
    ])
    df = ConstructSegments(gtf, bed, 0).run()
    assert df["pas_id"].tolist() == ["inner", "."]
    # The inner PAS keeps its own upstream sub-segment.
    assert tuple(df.loc[0, ["start", "end"]]) == upstream


@pytest.mark.parametrize(
    "rows",
    [
        [["chr1", 1000, 1001, "edge", 10.0, "+"]],  # only an edge PAS
        [["chr1", 2000, 2001, "other_strand", 10.0, "-"]],
    ],
)
def test_segments_without_quantifiable_pas_are_omitted(tmp_path, rows):
    gtf = _write_gtf(tmp_path / "g.gtf", 1000, 5000, "+")
    bed = tmp_path / "a.bed.gz"  # gzipped atlases are accepted
    with gzip.open(bed, "wt") as fh:
        fh.write("".join("\t".join(map(str, r)) + "\n" for r in rows))
    assert ConstructSegments(gtf, str(bed), 0).run().empty


def test_segments_table_roundtrip(tmp_path, synthetic_data):
    out = tmp_path / "segments.tsv"
    cs = ConstructSegments(synthetic_data["gtf"], synthetic_data["atlas"], 200)
    df = cs.run(str(out), out_debug_prefix=str(tmp_path / "dbg"))
    assert list(df.columns) == SEGMENTS_TSV_COLUMNS
    assert df["subsegment_id"].is_unique
    # What `quant` reads back is exactly what `full` uses in memory.
    pd.testing.assert_frame_equal(read_segments_tsv(str(out)), df)
    genes = pd.read_csv(tmp_path / "dbg_genes.bed", sep="\t", header=None)
    assert len(genes) == 8
