# PAQR3: poly(A) site usage from RNA-Seq

[![license][badge-license]][badge-url-license]

PAQR3 quantifies the relative usage of poly(A) sites (PAS) from standard,
strand-specific RNA-Seq coverage. Alternative polyadenylation shows up in
coverage as a drop at each used PAS. PAQR3 locates PAS from an atlas such as
[PolyASite](https://polyasite.unibas.ch), finds the coverage drops that are
supported by the data, and reports each PAS's share of its segment and of
its gene. The observed signal is combined with the atlas expression as a
prior.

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

Segmentation depends only on the annotation and the atlas. Run it once, then
quantify each sample against the same segments:

```bash
paqr3 segment -a annotation.gtf -pa atlas.bed -o segments/

paqr3 quant -s segments/output_segments.tsv \
    -c-pos sample1.plus.bw -c-neg sample1.minus.bw -o results/ -t 8
```

`paqr3 full` runs both steps in one go and gives identical results. Run
`paqr3 <command> --help` for all options.

## Inputs

| Input | Format |
|---|---|
| Annotation (`-a`) | GTF with `gene`, `transcript` and `exon` features carrying `gene_id` and `transcript_id`. |
| PAS atlas (`-pa`) | BED6, optionally gzipped: column 4 is the PAS ID, column 5 the PAS expression in RPM (e.g. PolyASite), column 6 the strand. |
| Coverage (`-c-pos`, `-c-neg`) | Two BigWigs with per-base coverage of reads from transcripts on the `+` and `−` strand. For dUTP (reverse-stranded) libraries, deepTools `bamCoverage --binSize 1 --filterRNAstrand forward` / `reverse` produces them. |
| Chromosome sizes (`-cs`) | `chrom<TAB>size`; only needed with `--emit`. |

All inputs must use the same chromosome names (`chr1` vs `1`). PAQR3 stops if
the annotation and the atlas, or the segments and a BigWig, share no
chromosome, and warns if some are missing from a BigWig.

On the human genome (GENCODE, PolyASite 3.0), `segment` takes about 2 min and
`quant` about 4 min per sample with 8 threads and about 8 GB of memory.

## Method

**1. Segments.** Each gene's exons and introns, with terminal exons extended
200 bp downstream (`-de`; never into the next gene on the same strand), are
cut into non-overlapping segments of four types:

| Type | ID letter | Segment |
|---|---|---|
| `TE` | `T` | the gene's terminal exon region: from the 5' edge of the terminal exon(s) with the most downstream 3' end to the end of the gene. One per gene, never split. |
| `EX` | `E` | exonic in every transcript that overlaps it |
| `IN` | `I` | intronic in every transcript that overlaps it |
| `AL` | `A` | exonic in some transcripts and intronic in others (e.g. alternative last exons, retained introns) |

The PAS inside a segment cut it into **sub-segments**: each sub-segment is the
stretch upstream of one PAS, and the trailing sub-segment (`pas_id` `.`) lies
downstream of the last one. Segments without PAS are not quantified, nor are
PAS on a segment's 5' edge, which have no upstream sub-segment. Atlas entries
that overlap or touch are combined into one PAS with their RPMs summed.

```
5' ── sub-segment 001 ──▼ PAS 1 ── sub-segment 002 ──▼ PAS 2 ── trailing ── 3'
      ███████████████████            ████████████              ███
```

**2. Observed usage.** PAQR3 asks after which PAS coverage drops. Each
*pattern* is a choice of PAS at which coverage drops; the PAS split the
segment's per-base coverage into consecutive groups. A pattern is kept if the
group means never increase in the 5'→3' direction and a one-way ANOVA over the
groups gives F ≥ `--f-stat-threshold` (default 100). The kept patterns are
combined, from the highest F down, as long as the combination stays monotone.
The drop at a selected PAS is the mean coverage of the group ending at it
minus that of the next group:

    observed_usage = drop / sum of the drops in the segment

PAS whose centres lie within `--cluster-distance` bp (default 250) of each
other are too close to separate by coverage; they are tested as one unit, and
the unit's drop is split among them in proportion to their atlas RPM. A
segment with a single PAS skips the F-test: its usage is 1 if the coverage
upstream of the PAS exceeds that downstream of it. Because coverage values of
neighbouring bases are not independent, F serves as a threshold, not as a
p-value.

**3. Posterior usage.** The atlas expresses PAS expression in RPM. To combine
the two, PAQR3 converts the drops of all quantified PAS of a sample into RPM
and blends them with the atlas (w = `--posterior-usage-weight`, default 0.5).
By default (`--posterior-blend usage`) the within-segment shares are blended,
with the same weight in every segment:

    observed_rpm    = drop / sum of the drops of all quantified PAS × 10^6
    posterior_usage = w · observed_usage + (1 − w) · atlas_usage
    posterior_rpm   = posterior_usage × sum of observed_rpm in the segment

With `--posterior-blend rpm` (the behaviour before this option existed) the
RPMs are blended instead:

    posterior_rpm   = w · observed_rpm + (1 − w) · atlas_rpm
    posterior_usage = posterior_rpm / sum of posterior_rpm in the segment

Because `observed_rpm` grows with the gene's expression and `atlas_rpm` does
not, the data then weigh more in highly expressed genes.

## Outputs

`paqr3 segment` writes `output_segments.tsv`, the input of `paqr3 quant`.
`paqr3 quant` and `paqr3 full` write to `<output-dir>/<sample>_results/`. The
sample name defaults to the BigWig file name up to its first `.` (both files
must agree) and is set with `-sid`. Tables are gzipped unless `--no-gzip` is
given. Coordinates are 0-based, half-open (as in BED).

**`<sample>_segment_results.tsv.gz`**: one row per segment with PAS.

| Column | Meaning |
|---|---|
| `chr`, `start`, `end`, `strand` | extent of the segment's sub-segments |
| `segment_id` | `<gene_id>:<type letter><number>`, numbered 5'→3' per type |
| `n_pas` | number of PAS in the segment |
| `status` | see below |
| `f_stat` | F of the best kept pattern; empty for single-PAS segments and segments that are not quantified |
| `eta_sq` | η² (SS_between / SS_total) of that same pattern; empty where `f_stat` is |
| `sum_drop_cov` | sum of the coverage drops; empty if not quantified |

| `status` | Meaning |
|---|---|
| `quantified` | a usage pattern was found; the segment's PAS are in the PAS table |
| `no_drop` | coverage does not drop after the PAS |
| `below_f_threshold` | no pattern reaches `--f-stat-threshold` |
| `too_many_pas` | more PAS clusters than `--max-pas-count` (default 10) |
| `zero_coverage` | no coverage in the segment |

**`<sample>_subsegment_results.tsv.gz`**: one row per sub-segment.

| Column | Meaning |
|---|---|
| `chr`, `start`, `end`, `strand` | sub-segment coordinates |
| `subsegment_id` | `<segment_id>:<number>`, numbered 5'→3' |
| `pas_id` | the PAS at the sub-segment's 3' end; `.` for the trailing sub-segment |
| `mean_cov` | mean per-base coverage |
| `atlas_rpm` | atlas expression of the PAS |
| `observed_rpm`, `posterior_rpm` | see Method; empty if the segment is not quantified |

**`<sample>_pas_results.tsv.gz`**: one row per PAS of a quantified segment.

| Column | Meaning |
|---|---|
| `chr`, `start`, `end`, `strand` | PAS coordinates (from the atlas) |
| `pas_id`, `subsegment_id` | PAS ID and the sub-segment upstream of it |
| `observed_usage` | share of the segment's coverage drop |
| `atlas_usage` | share of the segment's atlas RPM |
| `posterior_usage` | share of the segment's posterior RPM |

Each usage column sums to 1 per segment.

**Optional BigWigs** (`--emit`, requires `-cs`), one per strand
(`<sample>_<value>.pos.bw` / `.neg.bw`):

| `--emit` | Values |
|---|---|
| `mean_cov` | `mean_cov` over each sub-segment |
| `observed` | `observed_usage`, `observed_rpm` at each PAS |
| `posterior` | `posterior_usage`, `posterior_rpm` at each PAS |
| `atlas` | `atlas_usage`, `atlas_rpm` at each PAS |
| `all` | all of the above |
| `debug` | all BigWigs and a per-segment JSON of the evaluated patterns; `segment` and `full` also write BED files of genes, segments, sub-segments and PAS (`segment` accepts only this mode) |

## Main options

| Option | Default | |
|---|---|---|
| `-de`, `--downstream-exon-extension` | 200 | bp added downstream of terminal exons |
| `-cd`, `--cluster-distance` | 250 | PAS closer than this are tested as one unit (0: off) |
| `-mpc`, `--max-pas-count` | 10 | maximum PAS clusters per segment |
| `-fst`, `--f-stat-threshold` | 100 | minimum F for a usage pattern |
| `-puw`, `--posterior-usage-weight` | 0.5 | weight of the data vs. the atlas, 0–1 |
| `-pb`, `--posterior-blend` | usage | blend RPMs (`rpm`) or within-segment usages (`usage`); see Method |
| `-t`, `--threads` | 1 | threads/processes for coverage reading and testing |

## Citation

If you use PAQR3, please cite it as given in [CITATION.cff](CITATION.cff)
(GitHub: "Cite this repository"). Changes between versions are listed in
[CHANGELOG.md](CHANGELOG.md).

## License

MIT License, see [LICENSE](LICENSE).

[badge-license]: <https://img.shields.io/badge/License-MIT-blue.svg>
[badge-url-license]: <LICENSE>
