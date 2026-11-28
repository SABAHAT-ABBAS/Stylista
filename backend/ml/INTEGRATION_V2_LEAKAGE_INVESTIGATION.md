# Stylista V2 Split Leakage Investigation

## Executive findings

- The split files contain **3,781** shared item IDs between train and validation, **84** between train and test, and **34** between validation and test. These are catalog-item overlaps across different outfits; shared item IDs alone do not share a compatibility label.
- Outfit IDs are disjoint, but one exact ordered five-item outfit is present in train and validation under different outfit IDs. Each positive label is consistent with the dataset semantics; the exact sample crossing the split boundary is a validation leak, not a label error.
- No exact item combination, ordered or order-independent, is shared between train/test or validation/test.
- No reference string is shared across splits. The duplicated train/validation sample uses different split-local references because its outfit IDs differ.
- Within test, one compatibility record is duplicated with contradictory labels for the exact same references and items. The `0` row is inconsistent with the repository's binary label semantics and the canonical positive outfit record.
- No source split or label was changed. Do not silently deduplicate or relabel these records.

## Method

Read-only inspection of `datasets/{train,valid,test}.json` and `datasets/compatibility_{train,valid,test}.txt`. Compatibility references were resolved using the corresponding split's outfit ID and item index. Comparisons covered:

1. Outfit IDs.
2. Ordered item sequences and order-independent item combinations across split pairs.
3. Compatibility item sequences/combinations and labels across split pairs.
4. Duplicate compatibility combinations within each split, including exact references and conflicting labels.
5. Shared catalog item IDs and their metadata categories.

No integration, model training, dataset write, or feature-extraction write was run.

## Source provenance and label semantics

The available workspace contains the materialized split files but no script that creates `train.json`, `valid.json`, `test.json`, or the compatibility text files, and no negative-sample generator. The local code is downstream:

- [`preprocessing/analyze_compatibility.py`](./preprocessing/analyze_compatibility.py) calls label `1` “Compatible” and label `0` “Incompatible”.
- [`features/build_final_datasets.py`](./features/build_final_datasets.py) parses the first token of each compatibility line as an integer, appends that value unchanged to `y`, and documents the output as `1 positive, 0 negative`.
- [`features/integration.py`](./features/integration.py) also parses `0`/`1` and preserves the label; it does not generate compatibility examples.
- [`features/extract_clip_features_full.py`](./features/extract_clip_features_full.py) reads image IDs/images and writes CLIP embeddings. It does not read split labels or compatibility files, so feature extraction did not create either inconsistency.

The original negative-sample/split-generation step is therefore not available to identify the exact upstream operation that introduced the records. The `compatibility_test.txt` line with two spaces after `0` is parsed normally by `.split()`; whitespace is not the cause.

## Shared catalog items

| Pair | Shared item IDs | Occurrences in first split | Occurrences in second split | Interpretation |
|---|---:|---:|---:|---|
| Train / validation | 3,781 | 6,865 | 4,197 | Reused catalog items in different outfits; additionally contains the exact duplicated outfit below |
| Train / test | 84 | 211 | 88 | Catalog reuse only; no repeated compatibility combination found |
| Validation / test | 34 | 47 | 37 | Catalog reuse only; no repeated compatibility combination found |

The shared items span ordinary clothing/product categories (tops, bottoms, shoes, bags, outerwear, accessories, jewellery, sunglasses, hats, scarves, and all-body items). The overlaps therefore reflect catalog reuse, not duplicated IDs accidentally treated as distinct strings. Item overlap still means the data are **not item-disjoint**; it is a leakage concern if evaluation requires item-disjoint splits.

## Confirmed train/validation duplicate

| Split | Outfit ID | Compatibility line | Label | Ordered item IDs | Split-local references |
|---|---|---:|---:|---|---|
| Train | `200124403` | 15,958 | 1 | `163909255, 167125328, 142279484, 168399753, 171845208` | `200124403_1` … `200124403_5` |
| Validation | `203714166` | 2,237 | 1 | `163909255, 167125328, 142279484, 168399753, 171845208` | `203714166_1` … `203714166_5` |

The outfit IDs and reference strings differ, but both the ordered sequence and the order-independent five-item combination match exactly. Each compatibility row references every item in its own source outfit and has label `1`. Thus each label is valid under the positive-example semantics, but the same fully specified sample is represented in both train and validation. The observable cause is duplicate outfit content under different IDs crossing the split boundary; the absent upstream split builder prevents determining whether it arose from duplicate source outfits or a split process that did not group identical item sets.

## Test-split contradictory label

`compatibility_test.txt` contains the exact same references on two rows:

| Test line | Label | References | Resolved item IDs |
|---:|---:|---|---|
| 4,967 | 1 | `223229260_1`, `223229260_2` | `168382353, 212000739` |
| 20,112 | 0 | `223229260_1`, `223229260_2` | `168382353, 212000739` |

These are identical references and identical ordered items with opposing labels. Both references resolve to the two items in the canonical `test.json` outfit `223229260`; line 4,967 (`1`) is the positive sample matching that outfit, while line 20,112 (`0`) assigns the negative label to the exact same sample. Under the repository's `1 = positive / compatible`, `0 = negative / incompatible` semantics, both labels cannot be valid for this identical record. This is a genuine label inconsistency in the materialized test data, not a parsing or feature-extraction issue. The evidence strongly implicates the negative row, but the missing upstream generator/source manifest means its exact cause and authoritative correction cannot be proven. Do not flip the label without confirmation.

## Other repeated compatibility combinations within splits

| Split | Repeated combination groups | Extra rows | Finding |
|---|---:|---:|---|
| Train | 1 | 1 | Lines 1,149 and 2,979 repeat the same ordered five-item sequence; both labels are 1, references use different outfit IDs |
| Validation | 0 | 0 | No repeated item combination found |
| Test | 6 | 7 | Five groups repeat with label 1; the sixth is the contradictory-label case above |

The remaining repeated test combinations (all label 1) are:

- Lines 469 / 14,050: items `202222440, 203160315`.
- Lines 3,443 / 11,887: items `205095267, 203160315`.
- Lines 7,127 / 7,884: items `78666499, 82252188, 83781980, 72336489`.
- Lines 7,168 / 8,359 / 11,178: items `76074145, 80658318, 82247874, 79107019`.
- Lines 8,379 / 12,030: items `183542281, 183542232, 168374070, 143251908, 183542149`.

These groups use distinct reference strings and outfit IDs. They are repeated compatibility samples within test, but do not have conflicting labels.

## Cross-split checks

| Check | Result |
|---|---|
| Shared outfit IDs | 0 for every split pair |
| Shared exact ordered outfits | 1 train/validation; 0 for other pairs |
| Shared order-independent outfit combinations | 1 train/validation; 0 for other pairs |
| Shared exact ordered compatibility combinations | 1 train/validation; 0 for other pairs |
| Shared order-independent compatibility combinations | 1 train/validation; 0 for other pairs |
| Shared reference strings across splits | 0 |
| Invalid/missing references or invalid labels | None observed in the prior source audit |

## Assessment and recommended action

1. **Validation correction is needed before using validation metrics or early stopping.** In a new versioned derived dataset (for example `datasets/derived_v2/`), retain train line 15,958 and exclude validation line 2,237 from validation scoring as a duplicate of that train sample. Record the source file, line, references, mapped item IDs, and exclusion reason in an exclusions manifest. Do not change either label or the original split files.
2. **Test correction is needed before reporting test metrics.** Quarantine both test lines 4,967 and 20,112 from scored test data until the upstream source is checked. This avoids choosing a label by assumption. If the dataset owner confirms line 20,112 is an erroneous negative, a later derived revision can retain line 4,967 and exclude only line 20,112, with the evidence recorded.
3. The test conflict does not require using test data in training; keep test held out. The train/validation duplicate primarily invalidates validation-based model selection, not the semantic correctness of the train label.
4. Item overlap by itself is compatible with an outfit-level evaluation, but not with an item-disjoint protocol. Decide the protocol separately; do not silently repartition the original data.
5. No repair is applied here. Keep the originals and their hashes unchanged; make any approved exclusions only in a separately versioned derived dataset and rerun split/label audits.

## Readiness impact

The data were **not ready for unqualified validation/test evaluation**: validation contained an exact positive sample already present in train, and test contained one contradictory-label pair. No original data needs to be changed; a versioned derived dataset should exclude the validation duplicate before validation-driven training and quarantine the test conflict before test scoring.

## Derived V2 preparation status

Created `datasets/derived_v2/` without changing the original files. The directory contains byte-identical copies of `train.json`, `valid.json`, `test.json`, and `compatibility_train.txt`, plus filtered `compatibility_valid.txt`, filtered `compatibility_test.txt`, and `manifest.json`. Excluded compatibility lines are blanked rather than removed so downstream `source_line_number` values still refer to original physical line numbers.

- Validation line 2,237 is excluded; retained valid rows: 5,999 (2,999 positive, 3,000 negative).
- Test lines 4,967 and 20,112 are both quarantined; retained test rows: 30,288 (15,144 positive, 15,144 negative).
- Train is unchanged: 33,990 rows (16,995 positive, 16,995 negative).
- All retained compatibility references resolve against the copied split JSON files. No exact compatibility item combination remains shared across split pairs.
- The V2 integration reads split and compatibility files from `datasets/derived_v2`; its parser skips blank exclusion lines while preserving their physical line numbers. Metadata, images, and feature sources remain on their original paths.
- The supported launcher, [`features/build_labeled_dataset.py`](./features/build_labeled_dataset.py), calls [`features/integration.py`](./features/integration.py), which uses `clip_full_v1` and `color_full_v2` and emits separate train/valid/test tables. [`features/build_final_datasets.py`](./features/build_final_datasets.py) is a legacy alternate targeting the same output directory and still uses `color_full_v1`; do not use it as the V2 runner.

The preparation script and tests are [`preprocessing/prepare_derived_v2.py`](./preprocessing/prepare_derived_v2.py), [`tests/test_prepare_derived_v2.py`](./tests/test_prepare_derived_v2.py), and [`tests/test_integration.py`](./tests/test_integration.py). Full integration and model training have not been run.
