# celltag 0.2.0

celltag checks the claimed identity of a human cell line from sequencing reads,
estimates the fraction of reads from another donor, and screens for mouse reads.
The same reference panel supports GRCh37 and GRCh38.

## Installation

With Python 3.10 or later, install from this directory:

```sh
python -m pip install .
python -m pip install '.[test]'  # optional test dependencies
python -m pytest
```

`count` uses `samtools` and `bcftools`. FASTQ and SRA inputs use a version of
`minimap2` with the `splice:sr` preset. SRA input also uses `fastq-dump` from the
SRA Toolkit. Segmented SRA sampling uses `vdb-dump`, `sra-stat` and, for cSRA
reference lookup, `align-info`.

## Rebuild the extended reference

Download `celltag-reference-v0.2.0.tar.gz` from the v0.2.0 release of this
repository and unpack it, which creates the directory `celltag-reference`:

```sh
tar -xzf celltag-reference-v0.2.0.tar.gz
```

Then run:

```sh
celltag rebuild-panel --public-bundle celltag-reference -o reference_v2.npz
```

This fetches the Broad Institute's 2013 Birdseed archive (4.57 GB), verifies its
size and SHA-256 against `birdseed.json`, and combines the array calls with
profiles derived from public sequencing reads. Pass `--birdseed-tar PATH` to
reuse a local archive or `--birdseed-tar URL` to use another copy. The build
uses about 12 GB of RAM and saves a compressed reference of about 1.5 GB. Use
`--threads N` to set the number of array parsing workers.

The reference contains 1,056 usable entries. The EFO-27 RNA profile uses
`CVCL_1192`, and its array profile uses the distinct entry ID
`CVCL_1192_ARRAY`. Both have Cellosaurus accession and donor group
`CVCL_1192`. Use `--preserve-benchmark-groups` to restore the archived
benchmark row order, IDs, names, donor groups and the four inactive rows.

The default Kelly entry uses the single array annotated as Kelly by Broad.
With `--preserve-benchmark-groups`, it uses the frozen benchmark's 45-array merge.

## Count and check a sample

```sh
celltag count --sra SRR8615758 --spots 1000000 --fasta GRCh37.fa \
  --panel celltag-reference/panel_sites_v2.npz -o sample.npz
celltag score --counts sample.npz --reference reference_v2.npz --claim CVCL_0031
celltag f --counts sample.npz --reference reference_v2.npz --claim CVCL_0031
```

Use `count --fastq R1.fq.gz R2.fq.gz` for paired reads, `--fastq reads.fq.gz`
for single-end reads, or `--bam aligned.bam` for a BAM aligned to the specified
assembly. SRA sampling takes the first two million spots by default. Set
`--spots` for a different budget or add `--segments` to sample ten evenly
spaced windows. `--metrics FILE` records downloaded bytes. `--refseq-dir DIR`
reuses local VDB reference files for cSRA.

With GRCh38 inputs, use `--assembly GRCh38` for counting, scoring and mixture
estimation. Counts from either assembly use the same panel column indices.
`--sites FILE` accepts a two-column CHROM/POS target table for the chosen
assembly. `--index FILE` accepts a matching minimap2 index, built with
`minimap2 -x splice:sr -k 14 -w 5 -d reference.mmi reference.fa` for RNA reads.

Run the species screen on its own with:

```sh
celltag species --fastq R1.fq.gz R2.fq.gz -o species.json
```

`species` also accepts `--sra` or `--bam`. It reports
`n_human_markers`, `n_mouse_markers`, `mouse_fraction` and `species_flag`.
It uses the included human and mouse 25-mers for reads and contig counts for
competitive BAMs with mouse contigs. With `count`, use
`--species-markers FILE` for an alternate marker table or
`--no-species-screen` to skip the screen.

## Build a custom reference

Create a tab-separated manifest with a unique `id` and a `counts` path in
each row. Paths may be absolute or relative to the manifest. Optional columns
are `name` for the display name, `group` for the donor group, and `ref_ok`
(`1` by default, `0` for an inactive row).

```sh
celltag build-ref --panel celltag-reference/panel_sites_v2.npz \
  --manifest refs.tsv -o custom_reference.npz
```

The inputs can be count NPZs or pre-called genotype NPZs. For a pre-called
input, provide `g` for all panel sites or `idx` and `g` for sparse calls.
Optional `strict_idx` and `strict_g` provide the strict homozygous mask.

## File formats and output

| NPZ | Fields |
| --- | --- |
| Site panel | `key` encodes sorted GRCh37 coordinates as `(chromosome_code << 29) + position`, with 1-based positions. `af` gives ALT frequencies. `key_grch38` gives matched GRCh38 coordinates, with zero for an unmapped site. |
| Counts | `idx` gives zero-based panel column indices. `r` and `a` give REF and non-REF read counts. `panel_id` identifies the coordinates and frequencies. `assembly`, `sample_id`, `n_total` and optional species fields describe the count operation. |
| Reference | `G` is an int8 matrix with one row per `ids` entry and one column per panel site. Values are `-1` for missing, `0` for REF homozygous, `1` for heterozygous, and `2` for ALT homozygous. `names`, `groups` and `ref_ok` describe rows. |
| Strict homozygous mask | Each reference ID has a pair of arrays named `idx\|ID` and `g\|ID`. These supply the site indices and 0/2 calls used by `f`. For a standalone mask without coordinates, add `--panel FILE` to `f`. |

`score` and `f` write JSON to stdout or to a file specified by `-o`.

- `score` reports `llr_claimed`, `n_claimed`, `call` and `call_ps`.
  With at least 500 shared sites, total log-likelihood ratios of at least
  +20 or at most −20 yield `consistent` or `rejected`. Scores in between
  yield `grey`. The per-site call uses ±0.2 and returns `weak` in between.
  Fewer than 500 shared sites yield `undeterminable`. An unavailable claimed
  reference yields `no_reference`. `best_ref` is the highest-scoring eligible entry. After a rejection,
  `identity_ref` is the eligible out-of-group match if its score is at least
  +20. `--compact` omits the complete `scores` dictionary.
- `f` estimates the foreign read fraction as `f_hat`, with a 95% genomic
  block-bootstrap interval `f_lo` to `f_hi`. `f_class` is
  `undeterminable` below 1,000 strict sites. With sufficient sites, detection
  requires `f_lo` of at least 0.025. The booleans `judge_f` and `det` report
  sufficient coverage and detection, respectively. The remaining classes are `none`,
  `mixture`, `replacement` and `unclear`. `--sample-id` sets the identifier
  used for thinning and bootstrapping.
- Both commands report the low-heterozygosity archive flag and pass through
  species-screen results when these fields are available in the counts.

## Data sources and licenses

The software is MIT-licensed. Public read-derived profiles and the accompanying
reference tables are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The public bundle's `public_reference_sources.tsv` lists the runs and BioProjects
used for each profile. CCLE RNA-seq reads are from
[BioProject PRJNA523380](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA523380).
The site coordinates and allele frequencies derive from
[1000 Genomes Project Phase 3](https://www.internationalgenome.org/).
The reference mapping uses names, accessions and relationships from
[Cellosaurus v57.0](https://www.cellosaurus.org/description.html), filtered to
panel entries and augmented with reference row IDs and donor groups.
The species markers derive from Ensembl release 113 human and mouse cDNAs.

The Birdseed array calls are obtained separately from the
[Broad Institute's CCLE legacy archive](https://data.broadinstitute.org/ccle_legacy_data/dna_copy_number/CCLE_SNP.Birdseed.Calls_2013-07-29.tar.gz)
under the [CCLE terms of access](https://depmap.org/portal/ccle/terms_and_conditions).
