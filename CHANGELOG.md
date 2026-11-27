# Changelog

## 0.2.0

- `rebuild-panel` rebuilds the extended reference of 1,056 entries (1,055 cell lines) from the Broad Institute's CCLE Birdseed archive and the public read-derived bundle. The default build uses, for Kelly, only the array that Broad annotates as Kelly; `--preserve-benchmark-groups` reproduces the reference used for the published benchmarks byte for byte.
- EFO-27 (CVCL_1192) array profile restored under its Cellosaurus accession.
- Scoring and mixture estimation on GRCh37 and GRCh38 coordinates, species screen from 25-mers, low-heterozygosity archive flag, segmented SRA sampling.

## 0.1.0

- `count`, `score`, `f` and `build-ref`.
