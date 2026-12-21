# PAQR3: poly(A) site usage from RNA-Seq

[![license][badge-license]][badge-url-license]
[![release_gh][badge-release-gh]][badge-url-release-gh]
[![ci][badge-ci]][badge-url-ci]
[![release_biocontainer][badge-release-biocontainer]][badge-url-release-biocontainer]
[![DOI:zenodo][badge-doi-zenodo]][badge-url-doi-zenodo]

PAQR3 estimates how much each poly(A) site (PAS) of a gene is used, from
standard strand-specific RNA-Seq. Where transcripts end at a PAS, read
coverage drops. PAQR3 takes the PAS from an atlas such as
[PolyASite](https://polyasite.unibas.ch), looks for these drops in each
sample, and reports the relative usage of every PAS, with the atlas
expression as a prior.

## Installation

```bash
conda install -c conda-forge -c bioconda paqr3
```

From source:

```bash
git clone https://github.com/zavolanlab/PAQR3.git
cd PAQR3/install
conda env create -f environment.yml   # environment-dev.yml adds the test tools
conda activate paqr3
```

## Quick start

Segmentation needs only the annotation and the atlas, so run it once and
quantify every sample against the same segments:

```bash
paqr3 segment -a annotation.gtf -pa atlas.bed -o segments/

paqr3 quant -s segments/output_segments.tsv \
    -c-pos sample1.plus.bw -c-neg sample1.minus.bw -o results/ -t 8
```

`paqr3 full` does both in one go, with identical results. Run
`paqr3 <command> --help` for all options.

## Inputs

| Input | Format |
|---|---|
| Annotation (`-a`) | GTF with `gene`, `transcript` and `exon` features carrying `gene_id` and `transcript_id` |
| PAS atlas (`-pa`) | BED6, optionally gzipped; column 4 is the PAS ID, column 5 its expression in RPM, column 6 the strand |
| Coverage (`-c-pos`, `-c-neg`) | one BigWig per strand with per-base coverage of reads from `+` and `−` strand transcripts, e.g. from deepTools `bamCoverage --binSize 1 --filterRNAstrand forward` / `reverse` (for dUTP libraries) |
| Chromosome sizes (`-cs`) | `chrom<TAB>size`, only needed with `--emit` |

All inputs must use the same chromosome names (`chr1` or `1`); PAQR3 stops
if they share none. On the human genome (GENCODE, PolyASite 3.0), `segment`
takes about 2 minutes and 4 GB of memory, and `quant` about 20 seconds and
less than 1 GB per sample with 8 threads.

## How it works

**Segments.** Each gene is cut into non-overlapping segments, based on the
annotation alone. Terminal exons are first extended 200 bp downstream
(`-de`), but never into the next gene on the same strand. There are three
kinds of segment:

- `T`: the terminal exon region, from the start of the gene's last exon(s)
  to the end of the gene. There is exactly one per gene and it is never
  split.
- `E`: exonic in every transcript that overlaps it.
- `I`: intronic in at least one transcript. Besides plain introns, this
  covers skipped exons, retained introns and alternative last exons.

The 3' end of a transcript never starts a new segment. When a transcript
ends inside another one's intron, its PAS and the coverage drop after it
stay in the same `I` segment, which runs on to the next exon.

The PAS in a segment cut it into sub-segments, one upstream of each PAS and
a trailing one after the last. Segments without a PAS are not quantified,
and neither is a PAS sitting on a segment's 5' edge, since there is nothing
upstream of it to compare. Atlas entries that overlap or touch are merged
into one PAS and their RPMs added up.

**Observed usage.** For each segment, PAQR3 tries the combinations of PAS
at which coverage could drop. A combination is kept if mean coverage never
rises from 5' to 3' and a one-way ANOVA across the resulting groups gives an
F of at least `--f-stat-threshold` (100). The kept combinations are merged,
highest F first, as long as the result stays monotone. The drop at a PAS is
the mean coverage before it minus the mean after it, and its observed usage
is its drop divided by the sum of drops in the segment.

PAS closer than `--cluster-distance` (250 bp) cannot be told apart by
coverage. They are tested together and share their drop in proportion to
their atlas RPM. A segment with a single PAS skips the ANOVA: the PAS gets a
usage of 1 if coverage drops after it. Because neighbouring bases are not
independent, F serves as a cutoff and not as a p-value.

**Posterior usage.** The observed usage is blended with the atlas usage (the
PAS's share of its segment's atlas RPM), with weight w =
`--posterior-usage-weight` (0.5):

    posterior_usage = w · observed_usage + (1 − w) · atlas_usage

For values on the RPM scale, the drops of all quantified PAS of a sample are
scaled to sum to one million (`observed_rpm`), and `posterior_rpm` splits
each segment's `observed_rpm` by the posterior usage.

## Outputs

`paqr3 segment` writes `output_segments.tsv`, which is the input of
`paqr3 quant`. `quant` and `full` write three tables to
`<output-dir>/<sample>_results/`. The sample name is the BigWig file name up
to its first `.`, unless set with `-sid`. Tables are gzipped unless
`--no-gzip` is given. Each starts with `chr`, `start`, `end`, `strand`
(0-based, half-open, as in BED).

| Table | One row per | Columns |
|---|---|---|
| `<sample>_segment_results.tsv.gz` | segment with a PAS | `segment_id`, `n_pas`, `status`, `f_stat`, `sum_drop_cov` |
| `<sample>_subsegment_results.tsv.gz` | sub-segment | `subsegment_id`, `pas_id`, `mean_cov`, `atlas_rpm`, `observed_rpm`, `posterior_rpm` |
| `<sample>_pas_results.tsv.gz` | PAS of a quantified segment | `pas_id`, `subsegment_id`, `atlas_usage`, `observed_usage`, `posterior_usage` |

Segment IDs are `<gene_id>:<T|E|I><number>`, numbered 5' to 3' for each
type, and sub-segment IDs add `:<number>`. The trailing sub-segment has
`pas_id` `.`. Each usage column sums to 1 within a segment. `f_stat` is the
highest F among the kept combinations, and is empty for single-PAS segments.

A segment's `status` tells whether it was quantified: `quantified` (its PAS
are in the PAS table), `no_drop` (coverage does not drop after the PAS),
`below_f_threshold`, `too_many_pas` (more PAS clusters than
`--max-pas-count`, 10) or `zero_coverage`.

With `--emit` (and `-cs`), `quant` and `full` also write BigWigs per strand,
`<sample>_<value>.pos.bw` and `.neg.bw`: `mean_cov` per sub-segment, and
`observed`, `posterior` or `atlas` usage and RPM at each PAS; `all` writes
all of them. `debug` adds a JSON of the evaluated combinations per segment
and BED files of the genes, segments, sub-segments and PAS; it is the only
`--emit` mode of `segment`.

## Main options

| Option | Default | |
|---|---|---|
| `-de`, `--downstream-exon-extension` | 200 | bp added downstream of terminal exons |
| `-cd`, `--cluster-distance` | 250 | PAS closer than this are tested together (0: off) |
| `-mpc`, `--max-pas-count` | 10 | maximum PAS clusters per segment |
| `-fst`, `--f-stat-threshold` | 100 | minimum F for a combination of drops |
| `-puw`, `--posterior-usage-weight` | 0.5 | weight of the data vs. the atlas, 0 to 1 |
| `-t`, `--threads` | 1 | worker processes for coverage reading and testing |

## Citation

If you use PAQR3, please cite it as given in [CITATION.cff](CITATION.cff)
(on GitHub: "Cite this repository"). Changes between versions are listed in
[CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE).

[badge-ci]: <https://github.com/zavolanlab/PAQR3/actions/workflows/tests.yml/badge.svg?branch=main>
[badge-doi-zenodo]: <https://zenodo.org/badge/926616511.svg>
[badge-license]: <https://img.shields.io/badge/license-MIT-blue.svg>
[badge-release-biocontainer]: <https://img.shields.io/badge/BioContainer-%20paqr3-blue?style=flat.svg>
[badge-release-gh]: <https://img.shields.io/github/v/tag/zavolanlab/PAQR3?color=C39BD3>
[badge-url-ci]: <https://github.com/zavolanlab/PAQR3/actions/workflows/tests.yml>
[badge-url-doi-zenodo]: <https://zenodo.org/badge/latestdoi/926616511>
[badge-url-license]: <LICENSE>
[badge-url-release-biocontainer]: <https://quay.io/repository/biocontainers/paqr3>
[badge-url-release-gh]: <https://github.com/zavolanlab/PAQR3/releases>
