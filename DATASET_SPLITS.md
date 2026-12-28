# Dataset construction and validation

The fixed population consists of the 11556 PubChem records with at least one of
the nine coarse labels derived from the H codes in the source CSV (`splits/main_split_cids.csv` and `splits/scaffold_split_cids.csv` record `cid`, `split`, `connectivity_smiles`, and the nine binary labels). The mapping
is in `build_pubchem_coarse_labels.py`. H statements, H codes and pictograms
are excluded from input fields. Signal words are retained where available.

| Evaluation | Unique train | Training rows | Validation | Test |
|---|---:|---:|---:|---:|
| Iterative multilabel stratification | 9244 | 12990 | 1156 | 1156 |
| Bemis–Murcko grouping | 9146 | 12901 | 1249 | 1161 |
| NITE Japan-GHS | — | — | — | 1053 |

1. The main split selects the test set at 0.10 with seed 123, then validation
   at 0.10/0.90 of the remainder with seed 124. Training seeds do not change IDs.
2. The scaffold split assigns whole nonchiral Bemis–Murcko scaffold groups
   with seed 123, targeting 80/10/10 while balancing labels. Empty scaffolds
   share one group. Unparseable structures share a separate group. The realized
   counts reflect whole-group allocation.
3. Only after partitioning, repeat a training record once if any of oxidizing,
   gas under pressure, CMR, STOT or environmental hazard is positive.
   Matching several labels does not increase the factor beyond two.
   The raw control file retains the first occurrence of each training ID.
4. NITE records are resolved through PubChem. Exclude full InChIKey matches
   against the entire labeled PubChem population and require a scoreable label.
   The primary evaluation covers 4630 known cells. The additional connectivity
   sensitivity analysis in the evaluator compares ConnectivitySMILES strings.
   It is distinct from the NITE builder's optional InChIKey-block export.

## Snapshot verification

- Merged PubChem CSV SHA-256: `e118c732a00c78522963e44c431f18674c1b7bc3fc9f99fb7ed0d7c6e659ea0d`
- English NITE XLSX SHA-256: `79e5cba0a79af3e60da39d9bbcc0e13c2581ab90b11dba90582b7e7cb720777c`

The build records local source digests in `sources/input_hashes.json`.
`paper_protocol.json` contains the expected SHA-256 of each ordered JSONL stream.
Each row is serialized as UTF-8 with sorted keys, compact separators, unescaped
Unicode and a single LF. Whitespace and object key order do not affect hashes.
Row order, IDs, labels, prompts, masks and training multiplicities do.

`python pipeline.py verify` checks the reference population, labels, prompt fields,
training multiplicities, partition membership, scaffold separation, NITE masks,
key overlap and all eight stream digests. A failure requires investigating the
input snapshot, cache, software versions or preprocessing. Do not replace the
reference hashes to force a match. Hashes detect a difference but cannot recover
unavailable records.
