"""Command-line interface for PAQR3."""

import argparse
import logging
import sys
from pathlib import Path

from paqr3.pipeline import PAQR3
from paqr3.version import __version__

logger = logging.getLogger(__name__)


def _require_file(path: str, flag: str) -> None:
    if not Path(path).is_file():
        print(f"Error: {flag} file not found: {path}", file=sys.stderr)
        sys.exit(1)


def _unit_interval(value: str) -> float:
    """argparse type: a float in [0, 1]."""
    x = float(value)
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {value}")
    return x


# ---------------------------------------------------------------------------
# Shared argument groups
# ---------------------------------------------------------------------------


_EMIT_CHOICES = [
    "mean_cov",
    "observed",
    "posterior",
    "atlas",
    "all",
    "debug",
]


def _add_common_args(p: argparse.ArgumentParser) -> None:
    """Arguments required by every sub-command."""
    p.add_argument(
        "--output-dir",
        "-o",
        required=True,
        help="Path to the output directory.",
    )
    p.add_argument(
        "--verbosity",
        "-v",
        choices=["INFO", "DEBUG"],
        default="INFO",
        help="Log verbosity level (default: INFO).",
    )


_DEBUG_BEDS = "debug BED files of genes, segments, subsegments and PAS"
_DEBUG_QUANT = "all BigWigs and a per-segment debug JSON"


def _add_emit_arg(
    p: argparse.ArgumentParser, choices: list[str], debug_help: str
) -> None:
    """Add --emit, restricted to the modes meaningful for the command.

    Args:
        p: Sub-command parser.
        choices: Allowed emit modes.
        debug_help: What 'debug' writes for this sub-command.
    """
    descriptions = {
        "mean_cov": "'mean_cov' → mean_cov BigWigs (per subsegment)",
        "observed": "'observed' → observed_usage + observed_rpm BigWigs",
        "posterior": "'posterior' → posterior_usage + posterior_rpm BigWigs",
        "atlas": "'atlas' → atlas_usage + atlas_rpm BigWigs",
        "all": "'all' → all four BigWig groups",
        "debug": f"'debug' → {debug_help}",
    }
    p.add_argument(
        "--emit",
        "-e",
        nargs="+",
        choices=choices,
        default=None,
        metavar="MODE",
        help=(
            "Additional outputs to write: "
            + "; ".join(descriptions[c] for c in choices)
            + ". Default: none."
        ),
    )


def _add_segment_args(p: argparse.ArgumentParser) -> None:
    """Add arguments specific to the segmentation stage."""
    p.add_argument(
        "--annotation",
        "-a",
        required=True,
        help="Path to the annotation GTF file.",
    )
    p.add_argument(
        "--pas-atlas",
        "-pa",
        required=True,
        help="Path to the PAS atlas BED file.",
    )
    p.add_argument(
        "--downstream-exon-extension",
        "-de",
        type=int,
        default=200,
        help="Bases to extend terminal exons downstream (default: 200).",
    )


def _add_quant_args(p: argparse.ArgumentParser) -> None:
    """Add arguments specific to the quantification stage."""
    p.add_argument(
        "--coverage-pos",
        "-c-pos",
        required=True,
        help="Path to the positive-strand coverage BigWig file.",
    )
    p.add_argument(
        "--coverage-neg",
        "-c-neg",
        required=True,
        help="Path to the negative-strand coverage BigWig file.",
    )
    p.add_argument(
        "--sample-id",
        "-sid",
        default=None,
        help=(
            "Sample identifier used for output filenames and directory. "
            "Defaults to the BigWig filename stem (before the first '.')."
        ),
    )
    p.add_argument(
        "--max-pas-count",
        "-mpc",
        type=int,
        default=10,
        help=(
            "Skip segments with more PAS clusters (see --cluster-distance) "
            "than this (default: 10)."
        ),
    )
    p.add_argument(
        "--f-stat-threshold",
        "-fst",
        type=float,
        default=100.0,
        help=(
            "Minimum F-statistic of a PAS usage pattern for a multi-PAS "
            "segment to be quantified (default: 100)."
        ),
    )
    p.add_argument(
        "--posterior-usage-weight",
        "-puw",
        type=_unit_interval,
        default=0.5,
        help=(
            "Weight w of the observed (coverage-derived) data in the "
            "posterior, between 0 (atlas only) and 1 (data only); see "
            "--posterior-blend (default: 0.5)."
        ),
    )
    p.add_argument(
        "--posterior-blend",
        "-pb",
        choices=["rpm", "usage"],
        default="usage",
        help=(
            "Scale of the posterior blend. rpm: posterior_rpm = w * "
            "observed_rpm + (1 - w) * atlas_rpm, normalised per segment "
            "(the data weigh more in highly expressed genes). usage: "
            "posterior_usage = w * observed_usage + (1 - w) * atlas_usage, "
            "the same weight in every segment (default: usage)."
        ),
    )
    p.add_argument(
        "--cluster-distance",
        "-cd",
        type=int,
        default=250,
        help=(
            "Maximum centre-to-centre distance (bp) to merge consecutive "
            "PAS into one cluster for ANOVA. 0 disables clustering "
            "(default: 250)."
        ),
    )
    p.add_argument(
        "--gzip",
        "-g",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Gzip-compress the results TSVs (default: true). "
            "Use --no-gzip to write plain TSVs."
        ),
    )
    p.add_argument(
        "--threads",
        "-t",
        type=int,
        default=1,
        help="Threads for BigWig reading and F-stat worker processes (default: 1).",
    )
    p.add_argument(
        "--chr-sizes",
        "-cs",
        default=None,
        help=(
            "Path to a two-column chromosome-sizes file (chrom TAB size). "
            "Required with --emit (every emit mode writes BigWigs)."
        ),
    )


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------


def _require_chr_sizes(args: argparse.Namespace) -> None:
    """Exit with an error if --emit is used without --chr-sizes."""
    if args.emit:
        if not args.chr_sizes:
            print(
                "Error: --chr-sizes is required with --emit "
                f"({', '.join(sorted(set(args.emit)))}).",
                file=sys.stderr,
            )
            sys.exit(1)
        _require_file(args.chr_sizes, "--chr-sizes")


def _run_segment(args: argparse.Namespace) -> None:
    """Handle the segment sub-command."""
    _require_file(args.annotation, "--annotation")
    _require_file(args.pas_atlas, "--pas-atlas")
    logger.info("Starting PAQR3 segmentation...")
    paqr3 = PAQR3(
        annotation_file=args.annotation,
        pas_atlas_file=args.pas_atlas,
        coverage_bw_pos="",  # not used in segment mode
        coverage_bw_neg="",
        output_dir=args.output_dir,
        downstream_exon_extension=args.downstream_exon_extension,
        max_pas_count=0,
        emit=args.emit,
    )
    paqr3.run_segment()


def _run_quant(args: argparse.Namespace) -> None:
    """Handle the quant sub-command."""
    _require_chr_sizes(args)
    _require_file(args.segments_tsv, "--segments-tsv")
    _require_file(args.coverage_pos, "--coverage-pos")
    _require_file(args.coverage_neg, "--coverage-neg")
    logger.info("Starting PAQR3 quantification...")
    paqr3 = PAQR3(
        annotation_file="",  # not used in quant mode
        pas_atlas_file="",
        coverage_bw_pos=args.coverage_pos,
        coverage_bw_neg=args.coverage_neg,
        output_dir=args.output_dir,
        downstream_exon_extension=0,
        max_pas_count=args.max_pas_count,
        f_stat_threshold=args.f_stat_threshold,
        posterior_usage_weight=args.posterior_usage_weight,
        pas_cluster_distance=args.cluster_distance,
        posterior_blend=args.posterior_blend,
        n_threads=args.threads,
        emit=args.emit,
        chr_sizes_file=args.chr_sizes,
        use_gzip=args.gzip,
    )
    paqr3.run_quant(args.segments_tsv, sample_name=args.sample_id)


def _run_full(args: argparse.Namespace) -> None:
    """Handle the full sub-command."""
    _require_chr_sizes(args)
    _require_file(args.annotation, "--annotation")
    _require_file(args.pas_atlas, "--pas-atlas")
    _require_file(args.coverage_pos, "--coverage-pos")
    _require_file(args.coverage_neg, "--coverage-neg")
    logger.info("Starting PAQR3 full pipeline...")
    paqr3 = PAQR3(
        annotation_file=args.annotation,
        pas_atlas_file=args.pas_atlas,
        coverage_bw_pos=args.coverage_pos,
        coverage_bw_neg=args.coverage_neg,
        output_dir=args.output_dir,
        downstream_exon_extension=args.downstream_exon_extension,
        max_pas_count=args.max_pas_count,
        f_stat_threshold=args.f_stat_threshold,
        posterior_usage_weight=args.posterior_usage_weight,
        pas_cluster_distance=args.cluster_distance,
        posterior_blend=args.posterior_blend,
        n_threads=args.threads,
        emit=args.emit,
        chr_sizes_file=args.chr_sizes,
        use_gzip=args.gzip,
    )
    paqr3.run_full(sample_name=args.sample_id)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point for the ``paqr3`` CLI."""
    parser = argparse.ArgumentParser(
        prog="paqr3",
        description=(
            "PAQR3: Poly(A) site quantification on standard RNA-Seq data."
        ),
    )
    parser.add_argument(
        "--version",
        "-v",
        action="version",
        version=(
            f"PAQR3 v{__version__}, "
            "(c) 2026 Zavolan Lab (zavolab-biozentrum@unibas.ch)"
        ),
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    # ---- segment ----
    p_seg = sub.add_parser(
        "segment",
        help="Run annotation-based segmentation only.",
        description=(
            "Parse a GTF annotation, extend terminal exons, split genes "
            "into segments and sub-segments at atlas PAS.  Produces a "
            "segments TSV "
            "(plus debug BEDs when --emit debug is set)."
        ),
    )
    _add_common_args(p_seg)
    _add_emit_arg(p_seg, ["debug"], _DEBUG_BEDS)
    _add_segment_args(p_seg)
    p_seg.set_defaults(func=_run_segment)

    # ---- quant ----
    p_quant = sub.add_parser(
        "quant",
        help="Run quantification from a segments TSV.",
        description=(
            "Read a segments TSV produced by 'paqr3 segment', compute "
            "coverage metrics, evaluate PAS usage models and output "
            "posterior usage and gene-level summaries."
        ),
    )
    _add_common_args(p_quant)
    _add_emit_arg(p_quant, _EMIT_CHOICES, _DEBUG_QUANT)
    p_quant.add_argument(
        "--segments-tsv",
        "-s",
        required=True,
        help="Path to the segments TSV produced by 'paqr3 segment'.",
    )
    _add_quant_args(p_quant)
    p_quant.set_defaults(func=_run_quant)

    # ---- full ----
    p_full = sub.add_parser(
        "full",
        help="Run segmentation and quantification end-to-end.",
        description=(
            "Run the complete PAQR3 pipeline: segmentation followed by "
            "quantification.  Equivalent to 'paqr3 segment' then "
            "'paqr3 quant'."
        ),
    )
    _add_common_args(p_full)
    _add_emit_arg(p_full, _EMIT_CHOICES, f"{_DEBUG_BEDS}, {_DEBUG_QUANT}")
    _add_segment_args(p_full)
    _add_quant_args(p_full)
    p_full.set_defaults(func=_run_full)

    args = parser.parse_args()
    logging.basicConfig(
        format="[{asctime}] {message}", style="{", datefmt="%Y-%m-%d %H:%M:%S"
    )
    logging.getLogger().setLevel(
        logging.DEBUG if args.verbosity == "DEBUG" else logging.INFO
    )
    args.func(args)
