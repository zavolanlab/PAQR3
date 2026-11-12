"""Unit tests for paqr3.construct_segments."""

import gzip
import os
import pathlib

import pandas as pd
import pytest

from paqr3.construct_segments import (
    SEGMENTS_TSV_COLUMNS,
    ConstructSegments,
)
from paqr3.models import Gene, Region, Transcript

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_gene(
    gene_id: str,
    exon_intervals: list[tuple[int, int]],
    strand: str = "+",
    chrom: str = "chr1",
) -> Gene:
    """Build a Gene with one transcript and the given exon intervals."""
    gene = Gene(gene_id, attributes={"gene_id": gene_id})
    tx = Transcript(f"{gene_id}_tx1", strand)
    for i, (start, end) in enumerate(exon_intervals):
        tx.add_region(
            Region(
                region_type="exon",
                chrom=chrom,
                start=start,
                end=end,
                strand=strand,
                exon_number=i + 1,
                attributes={
                    "gene_id": gene_id,
                    "transcript_id": f"{gene_id}_tx1",
                },
            )
        )
    gene.add_transcript(tx)
    return gene


def _make_multi_tx_gene(
    gene_id: str,
    transcripts_exons: list[list[tuple[int, int]]],
    strand: str = "+",
    chrom: str = "chr1",
) -> Gene:
    """Build a Gene with one transcript per entry in transcripts_exons."""
    gene = Gene(gene_id, attributes={"gene_id": gene_id})
    for ti, exon_intervals in enumerate(transcripts_exons):
        tx = Transcript(f"{gene_id}_tx{ti + 1}", strand)
        for i, (start, end) in enumerate(exon_intervals):
            tx.add_region(
                Region(
                    region_type="exon",
                    chrom=chrom,
                    start=start,
                    end=end,
                    strand=strand,
                    exon_number=i + 1,
                    attributes={
                        "gene_id": gene_id,
                        "transcript_id": f"{gene_id}_tx{ti + 1}",
                    },
                )
            )
        gene.add_transcript(tx)
    return gene


def _make_cs(**kwargs) -> ConstructSegments:
    """Return a ConstructSegments instance with dummy file paths."""
    return ConstructSegments(
        annotation_file=kwargs.get("annotation_file", ""),
        pas_atlas_file=kwargs.get("pas_atlas_file", ""),
        downstream_exon_extension=kwargs.get("downstream_exon_extension", 200),
    )


def _write_bed(path: str, rows: list) -> None:
    with open(path, "w") as fh:
        for row in rows:
            fh.write("\t".join(str(x) for x in row) + "\n")


# ---------------------------------------------------------------------------
# Private helpers: _gene_extent, _gene_chrom, _gene_strand
# ---------------------------------------------------------------------------


class TestGeneHelpers:
    def test_gene_extent_single_exon(self):
        cs = _make_cs()
        gene = _make_gene("g1", [(100, 200)])
        assert cs._gene_extent(gene) == (100, 200)

    def test_gene_extent_multiple_exons(self):
        cs = _make_cs()
        gene = _make_gene("g1", [(100, 200), (400, 600)])
        assert cs._gene_extent(gene) == (100, 600)

    def test_gene_chrom(self):
        cs = _make_cs()
        gene = _make_gene("g1", [(100, 200)], chrom="chrX")
        assert cs._gene_chrom(gene) == "chrX"

    def test_gene_strand_plus(self):
        cs = _make_cs()
        gene = _make_gene("g1", [(100, 200)], strand="+")
        assert cs._gene_strand(gene) == "+"

    def test_gene_strand_minus(self):
        cs = _make_cs()
        gene = _make_gene("g1", [(100, 200)], strand="-")
        assert cs._gene_strand(gene) == "-"

    def test_gene_chrom_no_transcripts_returns_none(self):
        cs = _make_cs()
        assert cs._gene_chrom(Gene("g_empty")) is None

    def test_gene_strand_no_transcripts_returns_none(self):
        cs = _make_cs()
        assert cs._gene_strand(Gene("g_empty")) is None


# ---------------------------------------------------------------------------
# define_exons_introns
# ---------------------------------------------------------------------------


class TestDefineExonsIntrons:
    def _run(self, gene):
        cs = _make_cs()
        cs.genes = {gene.gene_id: gene}
        cs.define_exons_introns()
        return cs

    def test_intron_created_between_two_exons(self):
        gene = _make_gene("g1", [(1000, 1500), (1700, 2000)])
        self._run(gene)
        tx = gene.transcripts["g1_tx1"]
        introns = [r for r in tx.regions if r.region_type == "intron"]
        assert len(introns) == 1
        assert introns[0].start == 1500
        assert introns[0].end == 1700

    def test_three_exons_produce_two_introns(self):
        gene = _make_gene("g1", [(100, 200), (300, 400), (500, 600)])
        self._run(gene)
        tx = gene.transcripts["g1_tx1"]
        introns = [r for r in tx.regions if r.region_type == "intron"]
        assert len(introns) == 2

    def test_single_exon_no_intron(self):
        gene = _make_gene("g1", [(1000, 2000)])
        self._run(gene)
        tx = gene.transcripts["g1_tx1"]
        introns = [r for r in tx.regions if r.region_type == "intron"]
        assert len(introns) == 0

    def test_terminal_exon_on_plus_strand(self):
        gene = _make_gene("g1", [(1000, 1500), (1700, 2000)], strand="+")
        self._run(gene)
        tx = gene.transcripts["g1_tx1"]
        exons = [r for r in tx.regions if r.region_type == "exon"]
        terminals = [e for e in exons if e.attributes.get("is_terminal_exon")]
        assert len(terminals) == 1
        assert terminals[0].end == 2000

    def test_terminal_exon_on_minus_strand(self):
        gene = _make_gene("g1", [(1000, 1500), (1700, 2000)], strand="-")
        self._run(gene)
        tx = gene.transcripts["g1_tx1"]
        exons = [r for r in tx.regions if r.region_type == "exon"]
        terminals = [e for e in exons if e.attributes.get("is_terminal_exon")]
        assert len(terminals) == 1
        assert terminals[0].start == 1000

    def test_non_terminal_exons_marked_false(self):
        gene = _make_gene("g1", [(1000, 1500), (1700, 2000)], strand="+")
        self._run(gene)
        tx = gene.transcripts["g1_tx1"]
        exons = sorted(
            [r for r in tx.regions if r.region_type == "exon"],
            key=lambda r: r.start,
        )
        assert exons[0].attributes["is_terminal_exon"] is False
        assert exons[1].attributes["is_terminal_exon"] is True


# ---------------------------------------------------------------------------
# construct_segments
# ---------------------------------------------------------------------------


class TestConstructSegments:
    def _setup_and_run(
        self,
        gene_id: str,
        exon_intervals: list[tuple[int, int]],
        strand: str = "+",
        ext: int = 200,
    ):
        gene = _make_gene(gene_id, exon_intervals, strand=strand)
        # Set gene boundary attributes as extend_gene_coordinates would.
        lo = min(s for s, e in exon_intervals)
        hi = max(e for s, e in exon_intervals)
        gene.attributes["start"] = lo - ext
        gene.attributes["end"] = hi + ext
        cs = _make_cs(downstream_exon_extension=ext)
        cs.genes = {gene_id: gene}
        cs.define_exons_introns()
        cs.construct_segments()
        return cs, gene

    def test_segments_non_overlapping(self):
        _, gene = self._setup_and_run("g1", [(1000, 1500), (1700, 2000)])
        segs = sorted(gene.segments, key=lambda s: s.start)
        for i in range(len(segs) - 1):
            assert segs[i].end <= segs[i + 1].start

    def test_segment_origins_labelled(self):
        _, gene = self._setup_and_run("g1", [(1000, 1500), (1700, 2000)])
        for seg in gene.segments:
            assert "segment_origin" in seg.attributes
            assert seg.attributes["segment_origin"] in (
                "EX", "IN", "TE", "AL",
            )

    def test_segment_numbers_sequential(self):
        _, gene = self._setup_and_run("g1", [(1000, 1500), (1700, 2000)])
        nums = [s.attributes["segment_number"] for s in gene.segments]
        assert nums == list(range(1, len(nums) + 1))

    def test_terminal_exon_is_one_segment(self):
        _, gene = self._setup_and_run("g1", [(1000, 1500), (1700, 2000)])
        te_segs = [
            s
            for s in gene.segments
            if s.attributes.get("segment_origin") == "TE"
        ]
        assert len(te_segs) == 1

    def test_minus_strand_segments_descending(self):
        _, gene = self._setup_and_run(
            "g1", [(1000, 1500), (1700, 2000)], strand="-"
        )
        starts = [s.start for s in gene.segments]
        assert starts == sorted(starts, reverse=True)

    def test_single_exon_gene_gets_one_te_segment(self):
        _, gene = self._setup_and_run("g1", [(1000, 2000)])
        origins = [s.attributes.get("segment_origin") for s in gene.segments]
        assert all(o == "TE" for o in origins)

    def _run_multi(
        self, gene_id, transcripts_exons, strand="+", ext=200
    ):
        gene = _make_multi_tx_gene(gene_id, transcripts_exons, strand=strand)
        cs = _make_cs(downstream_exon_extension=ext)
        cs.genes = {gene_id: gene}
        cs.define_exons_introns()
        cs.construct_segments()
        return cs, gene

    def test_mixed_region_labelled_alternative(self):
        # tx1/tx2 share a first exon 1000-1100 (real intron 1100-1300
        # before resuming at 1300); tx3 reads straight through as one
        # continuous exon 1000-1350 (intron retention), ending inside the
        # anchor. 1100-1300 is exonic for tx3 but intronic for tx1/tx2.
        _, gene = self._run_multi(
            "g1",
            [
                [(1000, 1100), (1300, 1400)],
                [(1000, 1100), (1300, 1400)],
                [(1000, 1350)],
            ],
        )
        origins = {
            (s.start, s.end): s.attributes.get("segment_origin")
            for s in gene.segments
        }
        assert origins[(1100, 1300)] == "AL"

    def test_only_one_te_segment_with_multiple_terminal_exons(self):
        # Same gene as above: tx3's terminal exon ends short of the gene's
        # 3' end (1400), so only tx1/tx2's last exon defines the island
        # and there is exactly one TE segment.
        _, gene = self._run_multi(
            "g1",
            [
                [(1000, 1100), (1300, 1400)],
                [(1000, 1100), (1300, 1400)],
                [(1000, 1350)],
            ],
        )
        te_segs = [
            s
            for s in gene.segments
            if s.attributes.get("segment_origin") == "TE"
        ]
        assert len(te_segs) == 1
        assert (te_segs[0].start, te_segs[0].end) == (1300, 1400)

    def test_shared_exon_before_alternative_not_terminal(self):
        # The shared 1000-1100 span (exonic for every transcript, upstream
        # of the TE island) must be plain EX, not TE and not AL.
        _, gene = self._run_multi(
            "g1",
            [
                [(1000, 1100), (1300, 1400)],
                [(1000, 1100), (1300, 1400)],
                [(1000, 1350)],
            ],
        )
        origins = {
            (s.start, s.end): s.attributes.get("segment_origin")
            for s in gene.segments
        }
        assert origins[(1000, 1100)] == "EX"

    def test_nested_exon_with_no_competing_intron_stays_one_te(self):
        # A second transcript's exon fully nested inside the first
        # transcript's single exon, with no intron anywhere in the gene,
        # must not fragment the terminal exon: still exactly one segment.
        _, gene = self._run_multi(
            "g1",
            [
                [(1000, 2000)],
                [(1400, 1500)],
            ],
        )
        assert len(gene.segments) == 1
        assert gene.segments[0].attributes.get("segment_origin") == "TE"

    @staticmethod
    def _origins(gene):
        return {
            (s.start, s.end): s.attributes.get("segment_origin")
            for s in gene.segments
        }

    def test_intron_inside_anchor_does_not_split_te(self):
        # ADSL-like: tx2 splices out 600-900, which lies inside tx1's long
        # terminal exon; the whole anchor exon stays one TE segment.
        _, gene = self._run_multi(
            "g1",
            [
                [(100, 200), (500, 1500)],
                [(100, 200), (500, 600), (900, 1000)],
            ],
        )
        assert self._origins(gene) == {
            (100, 200): "EX",
            (200, 500): "IN",
            (500, 1500): "TE",
        }

    def test_retained_intron_te_ending_inside_anchor_minus(self):
        # ATP5F1E-like (- strand): tx2's terminal exon (900-1600) retains
        # tx1's intron and ends inside tx1's anchor (100-1000). It must not
        # widen the island; its upstream body is AL, the shared exon EX.
        _, gene = self._run_multi(
            "g1",
            [
                [(100, 1000), (1500, 1600)],
                [(900, 1600), (2000, 2100)],
            ],
            strand="-",
        )
        origins = self._origins(gene)
        assert origins[(100, 1000)] == "TE"
        assert origins[(1000, 1500)] == "AL"
        assert origins[(1500, 1600)] == "EX"
        assert list(origins.values()).count("TE") == 1

    def test_upstream_te_three_prime_end_is_not_a_boundary(self):
        # CTSZ-like: tx2 ends at 750, inside tx1's intron 600-1000. No cut
        # at 750, so its PAS shares a segment with the drop after it, and
        # that segment (exonic in tx2, intronic in tx1) is AL.
        _, gene = self._run_multi(
            "g1",
            [
                [(100, 200), (500, 600), (1000, 2000)],
                [(100, 200), (500, 750)],
            ],
        )
        origins = self._origins(gene)
        assert origins[(600, 1000)] == "AL"
        assert not any(750 in (s, e) for s, e in origins)
        assert origins[(1000, 2000)] == "TE"

    def test_anchor_requires_exact_three_prime_end(self):
        # tx2's short last exon ends 30 bp past tx1's long one, so it alone
        # is the anchor; tx1's upstream body does not join the island.
        _, gene = self._run_multi(
            "g1",
            [
                [(100, 200), (1000, 2000)],
                [(100, 200), (1200, 1300), (1900, 2030)],
            ],
        )
        te_segs = [k for k, v in self._origins(gene).items() if v == "TE"]
        assert te_segs == [(1900, 2030)]

    def test_anchor_uses_unextended_three_prime_end(self):
        # BHLHE23-like (- strand): g2's two single-exon transcripts end 50 bp
        # apart (1000 vs 1050); extension is capped at g1's end (900), so
        # both extended exons start at 900. Only tx1 reaches the annotated
        # 3' end, so the island stops at its 5' edge (2000), not tx2's.
        g1 = _make_gene("g1", [(100, 900)], strand="-")
        g2 = _make_multi_tx_gene(
            "g2", [[(1000, 2000)], [(1050, 2070)]], strand="-"
        )
        cs = _make_cs(downstream_exon_extension=200)
        cs.genes = {"g1": g1, "g2": g2}
        cs.extend_gene_coordinates()
        cs.extend_exon_downstream()
        cs.define_exons_introns()
        cs.construct_segments()
        assert self._origins(g2) == {(900, 2000): "TE", (2000, 2070): "EX"}


# ---------------------------------------------------------------------------
# process_pas_atlas
# ---------------------------------------------------------------------------


class TestProcessPasAtlas:
    def test_basic_loading(self, tmp_path):
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [
            ["chr1", 1000, 1010, "cs1", 50.0, "+"],
            ["chr1", 2000, 2010, "cs2", 30.0, "+"],
        ])
        cs = ConstructSegments("", bed, 200)
        trees = cs.process_pas_atlas()

        assert cs.pas_df is not None
        assert len(cs.pas_df) == 2
        assert ("chr1", "+") in trees

    def test_nearby_sites_kept_separate(self, tmp_path):
        # A 1 bp gap is enough to keep two atlas sites apart.
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [
            ["chr1", 1000, 1005, "cs1", 40.0, "+"],
            ["chr1", 1006, 1012, "cs2", 60.0, "+"],
        ])
        cs = ConstructSegments("", bed, 200)
        cs.process_pas_atlas()
        assert len(cs.pas_df) == 2

    @pytest.mark.parametrize("second_start", [1005, 1003])  # touch, overlap
    def test_touching_or_overlapping_sites_combined(
        self, tmp_path, caplog, second_start
    ):
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [
            ["chr1", 1000, 1005, "cs_low", 20.0, "+"],
            ["chr1", second_start, 1012, "cs_high", 80.0, "+"],
            ["chr1", 2000, 2005, "cs_other", 10.0, "+"],
        ])
        cs = ConstructSegments("", bed, 200)
        with caplog.at_level("WARNING"):
            cs.process_pas_atlas()
        assert len(cs.pas_df) == 2
        first = cs.pas_df.iloc[0]
        assert (first["start"], first["end"]) == (1000, 1012)
        assert first["atlas_rpm"] == pytest.approx(100.0)  # summed
        assert first["rep_cs"] == "cs_high"  # highest-RPM entry
        assert "1 PAS were formed from overlapping or book-ended" in caplog.text

    def test_different_strands_not_merged(self, tmp_path):
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [
            ["chr1", 1000, 1005, "cs1", 40.0, "+"],
            ["chr1", 1000, 1005, "cs2", 60.0, "-"],
        ])
        cs = ConstructSegments("", bed, 200)
        trees = cs.process_pas_atlas()
        assert len(cs.pas_df) == 2
        assert ("chr1", "+") in trees
        assert ("chr1", "-") in trees

    def test_rep_cs_uses_name_field(self, tmp_path):
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [["chr1", 1000, 1005, "my_site", 40.0, "+"]])
        cs = ConstructSegments("", bed, 200)
        cs.process_pas_atlas()
        assert cs.pas_df.iloc[0]["rep_cs"] == "my_site"

    def test_rep_cs_fallback_for_dot_name(self, tmp_path):
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [["chr1", 1000, 1010, ".", 40.0, "+"]])
        cs = ConstructSegments("", bed, 200)
        cs.process_pas_atlas()
        rep_cs = cs.pas_df.iloc[0]["rep_cs"]
        assert rep_cs.startswith("chr1:")

    def test_pas_df_columns(self, tmp_path):
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [["chr1", 1000, 1010, "cs1", 50.0, "+"]])
        cs = ConstructSegments("", bed, 200)
        cs.process_pas_atlas()
        assert set(cs.pas_df.columns) == {
            "pas_id", "chrom", "start", "end", "strand", "atlas_rpm", "rep_cs"
        }


# ---------------------------------------------------------------------------
# _assign_segment_ids
# ---------------------------------------------------------------------------


class TestAssignSegmentIds:
    def _gene_with_segments(self, origins: list[str]) -> Gene:
        gene = Gene("ENSG1")
        for i, origin in enumerate(origins):
            seg = Region(
                region_type="segment",
                chrom="chr1",
                start=i * 100,
                end=(i + 1) * 100,
                strand="+",
                attributes={
                    "segment_number": i + 1,
                    "segment_origin": origin,
                },
            )
            gene.segments.append(seg)
        return gene

    def test_exon_prefix(self):
        cs = _make_cs()
        cs.genes = {"ENSG1": self._gene_with_segments(["EX"])}
        seg_id = cs._assign_segment_ids()[("ENSG1", 1)]
        assert ":E" in seg_id

    def test_intron_prefix(self):
        cs = _make_cs()
        cs.genes = {"ENSG1": self._gene_with_segments(["IN"])}
        seg_id = cs._assign_segment_ids()[("ENSG1", 1)]
        assert ":I" in seg_id

    def test_terminal_exon_prefix(self):
        cs = _make_cs()
        cs.genes = {"ENSG1": self._gene_with_segments(["TE"])}
        seg_id = cs._assign_segment_ids()[("ENSG1", 1)]
        assert ":T" in seg_id

    def test_alternative_prefix(self):
        cs = _make_cs()
        cs.genes = {"ENSG1": self._gene_with_segments(["AL"])}
        seg_id = cs._assign_segment_ids()[("ENSG1", 1)]
        assert ":A" in seg_id

    def test_counter_increments_per_type(self):
        cs = _make_cs()
        cs.genes = {"ENSG1": self._gene_with_segments(["EX", "IN", "EX", "TE"])}
        seg_id_map = cs._assign_segment_ids()
        ids = list(seg_id_map.values())
        e_ids = [i for i in ids if ":E" in i]
        assert len(e_ids) == 2
        assert any("E001" in i for i in e_ids)
        assert any("E002" in i for i in e_ids)

    def test_three_digit_zero_padded(self):
        cs = _make_cs()
        cs.genes = {"ENSG1": self._gene_with_segments(["EX"])}
        seg_id = cs._assign_segment_ids()[("ENSG1", 1)]
        assert "E001" in seg_id


# ---------------------------------------------------------------------------
# Full compute() on real test data
# ---------------------------------------------------------------------------


class TestComputeOnRealData:
    @pytest.fixture(scope="class")
    def computed_cs(self, test_gtf, test_atlas):
        cs = ConstructSegments(
            test_gtf, test_atlas, downstream_exon_extension=200
        )
        cs.compute()
        return cs

    def test_genes_parsed(self, computed_cs):
        assert len(computed_cs.genes) > 0

    def test_pas_df_populated(self, computed_cs):
        assert computed_cs.pas_df is not None
        assert len(computed_cs.pas_df) > 0

    def test_pas_df_required_columns(self, computed_cs):
        for col in (
            "pas_id", "chrom", "start", "end",
            "strand", "atlas_rpm", "rep_cs",
        ):
            assert col in computed_cs.pas_df.columns

    def test_genes_have_segments(self, computed_cs):
        genes_with_segments = [
            g for g in computed_cs.genes.values() if g.segments
        ]
        assert len(genes_with_segments) > 0

    def test_segments_table_not_empty(self, computed_cs):
        df = computed_cs.create_segments_tsv()
        assert not df.empty

    def test_segments_table_columns_and_dtypes(self, computed_cs):
        df = computed_cs.create_segments_tsv()
        assert list(df.columns) == SEGMENTS_TSV_COLUMNS
        assert str(df["pas_start"].dtype) == "Int64"
        assert str(df["pas_end"].dtype) == "Int64"

    def test_subsegment_ids_unique(self, computed_cs):
        df = computed_cs.create_segments_tsv()
        assert df["subsegment_id"].nunique() == len(df)

    def test_run_writes_tsv(self, tmp_path, test_gtf, test_atlas):
        cs = ConstructSegments(test_gtf, test_atlas, downstream_exon_extension=200)
        out_tsv = str(tmp_path / "segments.tsv")
        cs.run(out_tsv=out_tsv)

        assert os.path.exists(out_tsv)
        df = pd.read_csv(out_tsv, sep="\t")
        assert not df.empty
        for col in (
            "chr", "start", "end", "subsegment_id",
            "strand", "pas_id", "atlas_rpm",
        ):
            assert col in df.columns

    def test_run_without_tsv_still_populates(self, test_gtf, test_atlas):
        cs = ConstructSegments(test_gtf, test_atlas, downstream_exon_extension=200)
        cs.run(out_tsv=None)
        assert cs.pas_df is not None
        assert len(cs.genes) > 0

    def test_debug_beds_written(self, tmp_path, test_gtf, test_atlas):
        prefix = str(tmp_path / "dbg")
        cs = ConstructSegments(test_gtf, test_atlas, downstream_exon_extension=200)
        cs.run(out_tsv=None, out_debug_prefix=prefix)
        for suffix in ("_genes.bed", "_segments.bed",
                       "_subsegments.bed", "_pas.bed"):
            assert os.path.exists(prefix + suffix)

    def test_write_segments_pas_to_bed(self, tmp_path, test_gtf, test_atlas):
        cs = ConstructSegments(test_gtf, test_atlas, downstream_exon_extension=200)
        cs.compute()
        # Inject a gene with no transcripts to cover the else branch (line 1008)
        cs.genes["_EMPTY_GENE_"] = Gene("_EMPTY_GENE_")
        out_genes = str(tmp_path / "genes.bed")
        out_segs = str(tmp_path / "segs.bed")
        out_subs = str(tmp_path / "subs.bed")
        out_pas = str(tmp_path / "pas.bed")
        cs.write_segments_pas_to_bed(out_genes, out_segs, out_subs, out_pas)
        for path in (out_genes, out_segs, out_subs, out_pas):
            assert os.path.exists(path)


# ---------------------------------------------------------------------------
# parse_gtf_to_genes: skip paths (lines 123, 133, 153)
# ---------------------------------------------------------------------------


class TestParseGtfSkips:
    def _cs(self):
        return _make_cs()

    def test_nan_seqname_gene_skipped(self):
        import numpy as np
        cs = self._cs()
        gtf_df = pd.DataFrame([{
            "feature": "gene", "gene_id": "g_nan",
            "seqname": np.nan,
            "source": ".", "start": 1, "end": 100,
            "score": ".", "strand": "+",
        }])
        result = cs.parse_gtf_to_genes(gtf_df)
        assert "g_nan" not in result

    def test_orphan_transcript_skipped(self):
        cs = self._cs()
        gtf_df = pd.DataFrame([{
            "feature": "transcript",
            "gene_id": "NONEXISTENT", "transcript_id": "t1",
            "seqname": "chr1", "source": ".", "start": 1, "end": 100,
            "score": ".", "strand": "+",
        }])
        result = cs.parse_gtf_to_genes(gtf_df)
        assert "NONEXISTENT" not in result

    def test_orphan_exon_skipped(self):
        cs = self._cs()
        gtf_df = pd.DataFrame([
            {"feature": "gene", "gene_id": "g1",
             "seqname": "chr1", "source": ".", "start": 1, "end": 200,
             "score": ".", "strand": "+"},
            {"feature": "exon", "gene_id": "g1",
             "transcript_id": "ORPHAN_TX",
             "seqname": "chr1", "source": ".", "start": 10, "end": 50,
             "score": ".", "strand": "+"},
        ])
        result = cs.parse_gtf_to_genes(gtf_df)
        assert "g1" in result
        assert not result["g1"].transcripts


# ---------------------------------------------------------------------------
# extend_gene_coordinates: skip paths (lines 205, 208, 237)
# ---------------------------------------------------------------------------


class TestExtendGeneCoordinatesSkips:
    def test_gene_no_transcripts_skipped(self):
        cs = _make_cs()
        cs.genes = {"empty": Gene("empty")}
        cs.extend_gene_coordinates()  # must not crash (line 205)

    def test_gene_with_empty_transcript_skipped(self):
        cs = _make_cs()
        gene = Gene("g1", attributes={})
        tx = Transcript("t1", "+")  # no regions → chrom is None
        gene.add_transcript(tx)
        cs.genes = {"g1": gene}
        cs.extend_gene_coordinates()  # must not crash (line 208)

    @pytest.mark.parametrize("strand", ["+", "-"])
    def test_extension_book_ends_neighbour(self, strand):
        # The downstream gene is 100 bp away (< 200 bp extension): the
        # extended gene must end exactly at it on both strands, no gap.
        if strand == "+":
            genes = {"a": _make_gene("a", [(0, 1000)], "+"),
                     "b": _make_gene("b", [(1100, 2000)], "+")}
        else:
            genes = {"a": _make_gene("a", [(0, 1000)], "-"),
                     "b": _make_gene("b", [(1100, 2000)], "-")}
        cs = _make_cs(downstream_exon_extension=200)
        cs.genes = genes
        cs.extend_gene_coordinates()
        if strand == "+":
            assert genes["a"].attributes["end"] == 1100
        else:
            assert genes["b"].attributes["start"] == 1000

    def test_overlapping_minus_genes_while_loop(self):
        cs = _make_cs(downstream_exon_extension=200)
        gene1 = _make_gene("g1", [(1000, 2000)], strand="-")
        gene2 = _make_gene("g2", [(1800, 3000)], strand="-")
        cs.genes = {"g1": gene1, "g2": gene2}
        cs.extend_gene_coordinates()  # line 237 hit: prev_end >= gene_start


# ---------------------------------------------------------------------------
# extend_exon_downstream: skip paths (lines 251, 255, 277-278, 297-298)
# ---------------------------------------------------------------------------


class TestExtendExonDownstreamSkips:
    def test_gene_no_transcripts_skipped(self):
        cs = _make_cs()
        cs.genes = {"empty": Gene("empty")}
        cs.extend_exon_downstream()  # line 251

    def test_transcript_no_regions_skipped(self):
        cs = _make_cs()
        gene = Gene("g1", attributes={"start": 0, "end": 2000})
        tx = Transcript("t1", "+")
        gene.add_transcript(tx)
        cs.genes = {"g1": gene}
        cs.extend_exon_downstream()  # line 255

    def test_plus_gene_minus_strand_exon(self):
        cs = _make_cs(downstream_exon_extension=200)
        gene = Gene("g1", attributes={"start": 800, "end": 2200})
        tx = Transcript("t1", "+")
        tx.add_region(Region(
            region_type="exon", chrom="chr1",
            start=2000, end=2100, strand="-",
            attributes={"gene_id": "g1", "is_terminal_exon": True},
        ))
        gene.add_transcript(tx)
        cs.genes = {"g1": gene}
        cs.extend_exon_downstream()  # lines 277-278

    def test_minus_gene_plus_strand_exon(self):
        cs = _make_cs(downstream_exon_extension=200)
        gene = Gene("g1", attributes={"start": 800, "end": 2200})
        tx = Transcript("t1", "-")
        tx.add_region(Region(
            region_type="exon", chrom="chr1",
            start=1000, end=1100, strand="+",
            attributes={"gene_id": "g1", "is_terminal_exon": True},
        ))
        gene.add_transcript(tx)
        cs.genes = {"g1": gene}
        cs.extend_exon_downstream()  # lines 297-298


# ---------------------------------------------------------------------------
# construct_segments: empty gene skip (line 366)
# ---------------------------------------------------------------------------


class TestConstructSegmentsSkip:
    def test_empty_gene_skipped(self):
        cs = _make_cs()
        cs.genes = {"empty": Gene("empty")}
        cs.construct_segments()  # line 366, must not crash


# ---------------------------------------------------------------------------
# process_pas_atlas: error paths (lines 522-533, 536-537, 569-574)
# ---------------------------------------------------------------------------


class TestProcessPasAtlasErrorPaths:
    def test_invalid_rpm_value_defaults_to_zero(self, tmp_path):
        bed = str(tmp_path / "invalid_rpm.bed")
        _write_bed(bed, [["chr1", 100, 200, "cs1", "INVALID", "+"]])
        cs = ConstructSegments("", bed, 200)
        cs.process_pas_atlas()
        assert cs.pas_df is not None
        assert cs.pas_df.iloc[0]["atlas_rpm"] == pytest.approx(0.0)

    def test_comment_and_track_lines_skipped(self, tmp_path):
        bed = tmp_path / "atlas.bed"
        bed.write_text(
            "# comment\ntrack name=atlas\nbrowser position chr1:1-100\n"
            "chr1\t100\t110\tcs1\t5.0\t+\n"
        )
        cs = ConstructSegments("", str(bed), 200)
        cs.process_pas_atlas()
        assert cs.pas_df["rep_cs"].tolist() == ["cs1"]

    def test_three_col_bed_defaults(self, tmp_path):
        bed = str(tmp_path / "short.bed")
        _write_bed(bed, [["chr1", 100, 200]])
        cs = ConstructSegments("", bed, 200)
        cs.process_pas_atlas()
        assert cs.pas_df is not None
        assert cs.pas_df.iloc[0]["atlas_rpm"] == pytest.approx(0.0)

    def test_mid_loop_flush_with_dot_name(self, tmp_path):
        # First site "." name, then a non-mergeable second site
        # → mid-loop flush with rep_name="." → lines 569-574
        bed = str(tmp_path / "dot_name.bed")
        _write_bed(bed, [
            ["chr1", 100, 110, ".", 50.0, "+"],
            ["chr1", 300, 310, "cs2", 60.0, "+"],
        ])
        cs = ConstructSegments("", bed, 200)
        cs.process_pas_atlas()
        assert cs.pas_df is not None
        assert len(cs.pas_df) == 2
        assert cs.pas_df.iloc[0]["rep_cs"].startswith("chr1:")


class TestChromNameCheck:
    def test_no_shared_chrom_raises(self, tmp_path, synthetic_data):
        atlas = tmp_path / "atlas_no_chr.bed"
        atlas.write_text(
            pathlib.Path(synthetic_data["atlas"])
            .read_text()
            .replace("chr1\t", "1\t")
        )
        cs = ConstructSegments(synthetic_data["gtf"], str(atlas), 200)
        with pytest.raises(ValueError, match="No chromosome name is shared"):
            cs.compute()


class TestSegmentsWithoutPas:
    def test_no_atlas_sites_on_gene_strand_gives_empty_table(self, tmp_path):
        gtf = tmp_path / "g.gtf"
        gtf.write_text("".join(
            f"chr1\tt\t{f}\t1001\t5000\t.\t+\t.\t{a}\n"
            for f, a in (
                ("gene", 'gene_id "g";'),
                ("transcript", 'gene_id "g"; transcript_id "t";'),
                ("exon", 'gene_id "g"; transcript_id "t";'),
            )
        ))
        bed = tmp_path / "atlas.bed.gz"
        with gzip.open(bed, "wt") as fh:
            fh.write("chr1\t2000\t2001\tminus_site\t5.0\t-\n")
        assert ConstructSegments(str(gtf), str(bed), 0).run().empty


class TestEdgePasPairing:
    """A PAS on its segment's 5' edge has no upstream sub-segment; it is
    left out without shifting the pairing of the other PAS."""

    @pytest.mark.parametrize(
        "strand, edge_pas, inner_pas",
        [
            ("+", (1000, 1001), (2000, 2001)),  # segment starts at 1000
            ("-", (4999, 5000), (3000, 3001)),  # minus 5' edge is the end
        ],
    )
    def test_edge_pas_dropped_inner_pas_paired(
        self, tmp_path, strand, edge_pas, inner_pas
    ):
        gtf = tmp_path / "g.gtf"
        gtf.write_text("".join(
            f"chr1\tt\t{f}\t1001\t5000\t.\t{strand}\t.\t{a}\n"
            for f, a in (
                ("gene", 'gene_id "g";'),
                ("transcript", 'gene_id "g"; transcript_id "t";'),
                ("exon", 'gene_id "g"; transcript_id "t";'),
            )
        ))
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [
            ["chr1", *edge_pas, "edge", 10.0, strand],
            ["chr1", *inner_pas, "inner", 10.0, strand],
        ])
        df = ConstructSegments(str(gtf), bed, 0).run()
        assert df["pas_id"].tolist() == ["inner", "."]
        inner_row = df.iloc[0]
        if strand == "+":  # upstream of the inner PAS = after the edge PAS
            assert (inner_row["start"], inner_row["end"]) == (1001, 2000)
        else:
            assert (inner_row["start"], inner_row["end"]) == (3001, 4999)

    def test_segment_with_only_edge_pas_is_omitted(self, tmp_path):
        gtf = tmp_path / "g.gtf"
        gtf.write_text("".join(
            f"chr1\tt\t{f}\t1001\t5000\t.\t+\t.\t{a}\n"
            for f, a in (
                ("gene", 'gene_id "g";'),
                ("transcript", 'gene_id "g"; transcript_id "t";'),
                ("exon", 'gene_id "g"; transcript_id "t";'),
            )
        ))
        bed = str(tmp_path / "atlas.bed")
        _write_bed(bed, [["chr1", 1000, 1001, "edge", 10.0, "+"]])
        assert ConstructSegments(str(gtf), bed, 0).run().empty
