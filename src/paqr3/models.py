"""Data models for genomic annotation objects (Region, Transcript, Gene)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Region:
    """A genomic interval: exon, intron, segment or sub-segment.

    Attributes:
        region_type: "exon", "intron", "segment" or "subsegment".
        chrom: Chromosome or contig name.
        start: 0-based start coordinate (BED convention).
        end: 0-based end coordinate, exclusive (BED convention).
        strand: "+" or "-".
        exon_number: Exon index within the transcript, if applicable.
        intron_number: Intron index within the transcript, if applicable.
        attributes: Key-value pairs from the GTF attributes field.
        subsegments: Sub-segment regions nested within this region,
            populated by the segment-construction pipeline.
    """

    region_type: str
    chrom: str
    start: int
    end: int
    strand: str
    exon_number: int | None = None
    intron_number: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    subsegments: list[Region] = field(default_factory=list)



@dataclass(slots=True)
class Transcript:
    """A transcript composed of an ordered list of Region objects.

    Attributes:
        transcript_id: Unique identifier for this transcript.
        strand: "+" or "-".
        regions: Ordered list of exon/intron regions.
        attributes: Key-value pairs from the GTF attributes field.
    """

    transcript_id: str
    strand: str
    regions: list[Region] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    def add_region(self, region: Region) -> None:
        """Append a Region to this transcript's region list."""
        self.regions.append(region)



@dataclass(slots=True)
class Gene:
    """A gene composed of one or more Transcript objects.

    Attributes:
        gene_id: Unique identifier for this gene.
        transcripts: Mapping from transcript ID to Transcript object.
        attributes: Key-value pairs from the GTF attributes field.
        segments: Non-overlapping genomic segments built by the
            segment-construction pipeline.
    """

    gene_id: str
    transcripts: dict[str, Transcript] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)
    segments: list[Region] = field(default_factory=list)

    def add_transcript(self, transcript: Transcript) -> None:
        """Add a Transcript to this gene, keyed by transcript ID."""
        self.transcripts[transcript.transcript_id] = transcript
