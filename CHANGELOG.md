# Changelog

All notable changes to PAQR3 are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [0.9.0] - Unreleased

First public release.

### Added

- `status` column in the segment results: every segment with a PAS gets one
  row, with `quantified`, `zero_coverage`, `no_drop`, `below_f_threshold`
  or `too_many_pas`. Only `quantified` segments contribute PAS
  usages. New `n_pas` column (number of PAS in the segment).
- Checks for chromosome naming: an error if the annotation and the PAS
  atlas, or the segments and a BigWig, share no chromosome (e.g. `chr1`
  vs `1`); a warning if some segment chromosomes are missing from a BigWig.
- PAS atlases may be gzip-compressed; leading `#`, `track` and `browser`
  lines are skipped.
- The debug JSON reports the F of the pattern used (`selected_f_stat`)
  besides those of every evaluated pattern.
- `CITATION.cff` and this changelog.

### Changed

- Three segment types instead of four: the alternative type (`AL`, ID
  letter `A`) is gone. A segment is `E` only if it is exonic in every
  transcript that overlaps it, and `I` otherwise (skipped exons, retained
  introns, alternative last exons, and terminal exons that end inside
  another transcript's intron).
- The posterior blends within-segment usages instead of RPMs:
  `posterior_usage = w · observed_usage + (1 − w) · atlas_usage`, so the
  weight of the data no longer depends on the gene's expression;
  `posterior_rpm` is the segment's observed RPM split by the posterior usage.
- `--posterior-usage-weight` (`w`) defaults to 0.5 and must lie in [0, 1].
- `--f-stat-threshold` accepts floating-point values.
- Output columns: the segments TSV uses `chr` and `pas_id` (was `chrom`,
  `overlapping_pas_id`); `rna_sum_drop_cov` is now `sum_drop_cov`;
  `rna_monotone` is replaced by `status`.
- PAS coordinates are written as integers by all sub-commands.
- Atlas entries are no longer merged by distance. Only overlapping or
  book-ended entries are combined into one PAS, with their RPMs summed;
  close PAS are grouped at quantification by `--cluster-distance`.
- `--emit` for `paqr3 segment` accepts only `debug`; any `--emit` mode of
  `quant`/`full` requires `--chr-sizes`.
- Packaging moved to `pyproject.toml` with a `src/` layout; the pipeline
  module is now `paqr3.pipeline`.
- Faster, leaner quantification (about 15x faster and 10x less memory per
  sample): each segment's coverage is read in one BigWig call, BigWig
  reading runs in worker processes (`-t`; pyBigWig holds the GIL, so
  threads did not read in parallel), and the ANOVA works on per-sub-segment
  count/mean/M2 in float64 instead of per-base arrays. F and usages agree
  with the per-base computation up to floating-point rounding.
- The worker pools use the `forkserver` start method.
- BigWig output skips intervals that overlap an earlier one (e.g. from
  overlapping genes on the same strand) or extend past the chromosome end,
  with a warning, instead of failing.
- `CalculateCoverages` uses the same default cluster distance (250 bp) as
  the command line.

### Removed

- Gene-level usage (`gene_level_usage` column, `CalculateGeneLevelUsage`).
- `p_value` column (per-base coverage values are not independent, so the
  F-test p-value is not calibrated).
- `--merge-distance` option.
- `--gzip` option of `paqr3 segment` (it had no effect).
- Dependencies on `scipy` and `pybedtools` (the atlas is read with pandas,
  about 5x faster).

### Fixed

- `paqr3 full` ignored `--cluster-distance` and split the drop of a PAS
  cluster equally instead of by atlas RPM, so its results differed from
  `paqr3 segment` + `paqr3 quant`. Both now produce identical results.
- `paqr3 quant` read the segments TSV with pandas' default float parser,
  which can be off in the last digit, so atlas RPMs summed from book-ended
  entries, and the usages derived from them, differed from `paqr3 full` at
  the 1e-14 level. The TSV is now read back exactly.
- A PAS on the 5' edge of its segment shifted the pairing of PAS and
  sub-segments within that segment. Such PAS (no upstream sub-segment to
  measure a drop on) are now left out and reported in the log.
- With `--f-stat-threshold 0`, segments with flat coverage were reported as
  quantified with all-zero usages; they now get status `no_drop`.
- Downstream extension of a minus-strand gene near the chromosome start no
  longer produces negative coordinates.

[0.9.0]: https://github.com/zavolanlab/PAQR3/releases/tag/v0.9.0
