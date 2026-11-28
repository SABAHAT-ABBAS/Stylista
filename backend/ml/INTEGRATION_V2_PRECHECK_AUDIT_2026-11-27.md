# Stylista V2 Pre-Integration Audit

**Audit date:** 2026-11-27
**Scope:** Read-only pre-integration review. The V2 integration builder and model training were not run.

## Executive verdict

**NOT READY for full integration pending user review.** The original audit's 2.7 GiB retained-row estimate has been addressed by bounded CSV generation/writing, and the focused streaming tests pass. However, the complete peak including resident feature/metadata maps has not been measured, and the current available physical memory is about **0.99 GiB**. The leakage investigation also found one exact train/validation positive-sample duplicate and one contradictory-label pair within test. See [INTEGRATION_V2_LEAKAGE_INVESTIGATION.md](./INTEGRATION_V2_LEAKAGE_INVESTIGATION.md).

The C: drive has about **18.3 GiB free**, sufficient for the earlier estimated **roughly 1.5-1.8 GB** of output and staging. Full integration and model training remain unrun; wait for explicit user approval.

## Check results

| Check name | Expected result | Actual result | Status |
|---|---|---|---|
| CLIP feature source | 152,785 unique string IDs; `(152785, 512)` float32 array; finite, normalized rows; exact required-ID coverage | 152,785 IDs and rows; shape `(152785, 512)`; float32; 0 duplicate, blank, missing, or unexpected IDs; all values finite; 0 rows outside unit-norm tolerance 0.001; extraction summary passed | **PASS** |
| Colour feature source | 152,785 unique string IDs with the expected 31-column schema and exact required-ID coverage | 152,785 records; exact schema; 0 duplicate, blank, missing, or unexpected IDs; 0 invalid colour rows or percentage-sum errors; extraction summary passed | **PASS** |
| Required-image coverage | Manifest IDs match image files with no missing, duplicate, or unexpected IDs | Manifest and directory each cover 152,785 IDs; 0 duplicate manifest IDs, duplicate image stems, missing IDs, or unexpected image IDs; coverage 100%. Existing image validation summary also reports 152,785 valid images and 0 unreadable/corrupt images | **PASS** |
| Metadata coverage and schema | Required IDs are represented; no duplicate metadata IDs; consistent record schema | 251,008 string IDs; 0 duplicate JSON keys; all 152,785 required IDs present; 98,223 metadata-only IDs; all records are objects and use the same seven fields: `category_id`, `catgeories`, `description`, `related`, `semantic_category`, `title`, `url_name` | **PASS** |
| Outfit and compatibility inputs | Expected split sizes; no duplicate outfit IDs, invalid labels, missing item references, or out-of-manifest items | Counts and label/reference checks are detailed below; all checked successfully | **PASS** |
| Cross-split leakage and labels | No unintended duplicated samples or conflicting labels | 0 shared outfit IDs, but one exact five-item positive sample is duplicated across train/validation; test contains the same references/items with labels 1 and 0. Full details are in the leakage investigation report | **FAIL / REVIEW REQUIRED** |
| Original split-file immutability | Original files unchanged | All six train/validation/test JSON and compatibility-file SHA-256 hashes match the baseline recorded below; no split source was written during the refactor or tests | **PASS** |
| V2 paths and output protection | Read full sources; write only to new `integrated_v2`; preserve V1 and extraction outputs | Builder defaults to `features/integrated_v2`; launcher selects the same directory; full CLIP and colour source directories are selected. Existing targets are rejected, protected feature/dataset locations are blocked, and output is staged beside the target before rename | **PASS** |
| Compact CLIP storage | No per-item 512-column CLIP CSV; explicit item-to-row mapping | Item rows use `clip_row`; the full float32 array is copied to `clip_embeddings.npy`; `clip_item_to_row.csv` enumerates the source ID order. Item embeddings are not expanded into item CSV columns. Aggregate 512-value means are still emitted in outfit/compatibility CSVs; see storage risk | **PASS with caveat** |
| Disk capacity | Sufficient space for output and staging | C: has 19,650,945,024 bytes free (about 18.3 GiB); estimated V2 output/staging is roughly 1.5-1.8 GB | **PASS** |
| Memory capacity | Bounded row buffers and sufficient total process memory | Rows are now generated incrementally and written in batches of 256. Applying the prior 57,196-byte sample-row estimate to the maximum 257 retained wide rows gives about 14.0 MiB of row dictionaries. Source maps, one split's JSON objects, and runtime overhead remain resident; their combined peak was not measured. Current free physical memory is about 0.99 GiB | **WARNING / VERIFY BEFORE RUN** |
| Integration dependencies | Required runtime dependencies installed | Python 3.12.9; NumPy 2.4.5 and pandas 3.0.3 are installed. Integration's colour helper uses the standard-library `colorsys`. These satisfy the integration imports; extractor-only packages are not needed for integration | **PASS** |

## Source feature validation

### CLIP

- `clip_full_v1/clip_item_ids.csv`: 152,785 rows, `item_id` column, all CSV IDs represented as strings.
- `clip_full_v1/clip_embeddings.npy`: 152,785 rows x 512 columns, `float32`, 312,903,808 bytes.
- Duplicate/blank IDs: 0.
- Missing required IDs: 0.
- Unexpected IDs: 0.
- Non-finite values: 0.
- Rows outside the extraction validator's 0.001 unit-norm tolerance: 0.
- `processing_summary.json` validation status: `passed`.

### Colour

- `color_full_v2/color_features.csv`: 152,785 rows and 31 columns (`item_id` plus five six-field colour records).
- Schema matches the expected colour extraction schema exactly.
- Duplicate/blank IDs: 0.
- Missing required IDs: 0.
- Unexpected IDs: 0.
- Invalid rows and percentage-sum errors: 0.
- `processing_summary.json` validation status: `passed`.

## Required images

`required_images_manifest.csv` contains 152,785 unique, nonblank IDs. The `required_images` directory contains 152,785 supported image files with unique stems. Manifest-to-directory comparison found no missing or unexpected IDs and **100% coverage**. The recorded image validation summary reports all 152,785 images valid, with no unreadable/corrupt files or invalid dimensions.

## Metadata

The metadata JSON has 251,008 records. Duplicate object keys were checked with a duplicate-rejecting JSON parser and none were found. Every record is an object and all records share one consistent seven-field schema. All required IDs are present. The 98,223 metadata-only IDs are outside the required-image set; they are not missing feature IDs and should not be treated as integration failures.

## Split and label validation

| Split | Outfits | Duplicate outfit IDs | Item occurrences / unique IDs | Compatibility rows | Label 0 / label 1 | Invalid labels | Unresolved references |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 16,995 | 0 | 85,935 / 71,967 | 33,990 | 16,995 / 16,995 | 0 | 0 |
| Validation | 3,000 | 0 | 15,288 / 14,657 | 6,000 | 3,000 / 3,000 | 0 | 0 |
| Test | 15,145 | 0 | 74,262 / 70,035 | 30,290 | 15,145 / 15,145 | 0 | 0 |

Across all splits, item IDs were nonblank and within the required manifest; no duplicate/conflicting outfit references were found. All compatibility rows had at least two references, and every reference resolved against its split-local outfit mapping.

| Pair | Shared outfit IDs | Shared item IDs |
|---|---:|---:|
| Train / validation | 0 | 3,781 |
| Train / test | 0 | 84 |
| Validation / test | 0 | 34 |

The zero shared outfit-ID count does not capture content duplicates: the leakage follow-up found one identical five-item outfit and positive compatibility record in train and validation under different IDs/references. Shared catalog items by themselves are item reuse, but the data are not item-disjoint. The evaluation policy and confirmed duplicate should be reviewed before using validation metrics. The test split also contains identical references/items with opposing labels. See the [leakage investigation report](./INTEGRATION_V2_LEAKAGE_INVESTIGATION.md) for row references and repeated-sample details.

Current source-file hashes (captured read-only):

| File | SHA-256 |
|---|---|
| `datasets/train.json` | `0a7c0f8dc60f420d133881f68fab7132966a09ed2102312e60ee603e96e4667c` |
| `datasets/valid.json` | `e3b3e2dca09333f84be8106d7922066c484605c301300314ae8e3c2ec46c7304` |
| `datasets/test.json` | `df650429c987d73b5d089f80f33ae33904dc03078d11091ca0f33f7c05bef076` |
| `datasets/compatibility_train.txt` | `4366744fe7f3416711aa58c169ba94ae415859a260124053ce6a424b43c562e0` |
| `datasets/compatibility_valid.txt` | `67739342a3cb0a0347c5bda688c989426203df9c0c690c33fa40b3d1c7af0966` |
| `datasets/compatibility_test.txt` | `7464ef2cd5502ae2e3ac7e80a0981da131137c52c9a191a93e5fb1bf08172c0e` |

All six hashes were compared after the refactor and test run and match the original audit baseline. Preserve this table for any subsequent run.

## Integration code review and resource estimates

The launcher and integration module consistently target `integrated_v2`. The builder reads the full CLIP and colour directories, memory-maps the CLIP array for validation/access, and preserves its row order when writing `clip_item_to_row.csv`. `item_features.csv` stores the corresponding `clip_row` rather than 512 item-level columns. It stages output in a temporary directory next to the destination, refuses an existing destination, and renames staging only after validation. The V1 directory and extraction output directories are protected. At audit time, `integrated_v2` and `.integrated_v2.tmp-*` did not exist.

There is an important distinction between compact **item** embeddings and the derived output tables: each outfit and compatibility row still contains 512 `clip_mean_*` CSV fields. The source split data produce 105,420 such rows. A sample of 1,024 CLIP vectors averaged 20.17 characters per serialized scalar, giving about **1.14 GB of aggregate-vector CSV values alone** (before other fields and delimiters). The existing V1 split tables total about 108 MB but were built with sparse legacy visual features; they are not a safe estimate of V2's dense-vector output.

The row-list accumulation described in the original audit has been removed. Item, outfit, compatibility, and mapping CSV rows are now generated incrementally and written in batches of 256; the writer holds the initial schema row plus at most 256 batch rows. Applying the prior measured 57,196-byte aggregate-row estimate gives about **14.0 MiB** for the maximum 257 wide row dictionaries, instead of 2.7 GiB for the train split. This is an estimate of the generated-row buffer only, not total process RSS.

The builder still retains the CLIP ID-to-array-view map, colour map, metadata map, required/image ID sets, a split's parsed outfit JSON and reference map, plus split coverage sets. Their combined peak memory has not been measured because full integration is prohibited. Current available physical memory is about **0.99 GiB**; the row-buffer fix removes the known multi-GiB risk but is not proof that total source-map residency will fit.

Disk inputs measured: CLIP array 312,903,808 bytes; colour CSV 32,621,238 bytes; metadata JSON 105,137,208 bytes; existing V1 directory 119,537,722 bytes. Estimated V2 output is roughly **1.5-1.8 GB**, including the CLIP copy, dense aggregate means, mappings, item features, reports, and split tables. This is a sample-based estimate; metadata text length and CSV quoting can move the total. Staging is on the same volume and is renamed in place, so it does not require a second complete output copy at publication time.

### Recommended corrections before execution

1. Review the confirmed train/validation duplicate, contradictory test labels, and intended item-overlap policy before interpreting evaluation metrics. Preserve the source splits and labels unless a separate correction is approved.
2. The known wide-row accumulation risk is addressed; if more memory assurance is required, measure the process peak in an approved, staged integration run before committing to an execution plan.
3. Keep the six hashes above as the source baseline; compare them again immediately before/after any future integration if immutability must be demonstrated.
4. No disk-space or dependency correction is currently indicated.

## Execution guard

No full integration, model training, or feature-extraction write was performed. A separate `datasets/derived_v2/` dataset has since been prepared from byte-verified split sources, with the three reviewed compatibility rows excluded by blanking and recorded in its manifest. Original split and feature files remain unchanged. `features/integrated_v2` and its staging directory are absent. Await explicit approval before running integration or training.
