# Feature Reference — `prediction/features.py`

This document describes every feature produced by `features.py` for the unit-price
prediction model. Features are built in `add_model_features()` /
`add_project_scope_features()` (row-level), by `HistoricalFeatureStore` (historical
price aggregates), by `SimilarItemPriceStore` (fuzzy neighbor prices), and by
`DescriptionEmbeddingTransformer` (text embeddings) inside `make_preprocessor()`.

## Feature count summary

| Group | Count | Constant |
|---|---|---|
| Row-level numeric | 39 | `NUMERIC_FEATURES` (38 + 1 market index) |
| Auxiliary numeric | 2 | `AUXILIARY_NUMERIC_FEATURES` |
| Categorical | 13 | `CATEGORICAL_FEATURES` |
| Historical group stats | 65 | 5 specs × 13 stats |
| Historical recent stats | 6 | `HISTORICAL_RECENT_STATS` |
| Historical derived | 4 | `HISTORICAL_DERIVED_FEATURES` |
| Similar-item price | 6 | `SIMILAR_ITEM_PRICE_FEATURES` |
| **Total (`all_model_features()`)** | **135** | `MODEL_FEATURES + HISTORICAL_NUMERIC_FEATURES` |
| Item-context embedding (added in preprocessing) | 64 | `item_context_embedding_01..64` |

The target is `unit_price`. All dates flow through a single `effective_date`
(see below), and training rows are always sorted chronologically.

---

## 1. Date features

`effective_date` is derived by `derive_effective_date()` with a three-level
fallback: `letting_date` → the `YYYY-MM` in `source_period_month` (day 1) →
`bid_year` + first month of `bid_quarter`. It is not itself a model feature but
everything time-related derives from it.

| Feature | Description |
|---|---|
| `effective_year` | Calendar year of `effective_date`. |
| `effective_month` | Month (1–12). |
| `effective_quarter` | Quarter (1–4). |
| `days_since_2010` | Days elapsed since 2010-01-01 — a continuous time trend the model can use for inflation/drift. |

## 2. Quantity features

| Feature | Description |
|---|---|
| `quantity` | Bid line-item quantity, coerced to numeric. |
| `log_quantity` | `log1p(quantity)` (quantity clipped at 0 first). Compresses the huge dynamic range; unit prices typically fall as quantity grows. |
| `is_quantity_one` | 1 if `quantity == 1`. Often signals lump-sum-like items. |
| `is_low_quantity` | 1 if `quantity <= 5`. |
| `is_high_quantity` | 1 if `quantity >= 10,000`. Bulk pricing regime. |
| `quantity_bucket` *(categorical)* | Quantity binned into `0-10`, `10-100`, `100-1k`, `1k-10k`, `10k-100k`, `100k+` (`QUANTITY_BUCKETS`). Also used as a key in one historical spec. |

## 3. Item-description text statistics

Computed on the uppercased, whitespace-normalized `item_description_clean` and
`project_description`.

| Feature | Description |
|---|---|
| `description_word_count` | Word count of the item description. Longer descriptions tend to mean more specialized items. |
| `description_char_count` | Character count of the item description. |
| `project_description_word_count` | Word count of the project description. |
| `project_description_char_count` | Character count of the project description. |
| `spec_number_count` | How many numbers (integers or decimals) appear in the item description — a proxy for how tightly specified the item is (e.g. `8" PIPE, CLASS 350`). |
| `has_measurement_spec` | 1 if the description contains a number followed by a measurement unit (`IN`, `INCH`, `FT`, `FOOT`, `FEET`, `YD`, `CY`, `SY`, `TON`, `LB`, `GAL`, `ACRE`, `PSI`) or a number with `"`/`'` marks (`MEASUREMENT_SPEC_PATTERN`). |

## 4. Unit flags

| Feature | Description |
|---|---|
| `is_lump_sum` | 1 if `unit_normalized == "LS"`. Lump-sum prices scale with project size, not per-unit rates. |
| `is_each_unit` | 1 if `unit_normalized == "EACH"`. |
| `is_lump_sum_or_mobilization` | 1 if the row is lump-sum **or** a mobilization item. This is `LUMP_SUM_SEGMENT_FEATURE` — the segment switch used by `SegmentedRegressor` and item routing in `ml_model.py`, because these items behave completely differently from normal unit-rate items. |

## 5. Item keyword flags

Regex flags over the uppercased item description. Each is 1.0 if the pattern matches.

| Feature | Matches |
|---|---|
| `item_has_mobilization` | `MOBILIZATION` / `MOBILISATION` / `MOB` |
| `item_has_removal` | `REMOVE`, `REMOVAL`, `SALVAGE`, `DISPOSE` |
| `item_has_maintenance` | `MAINT`, `REPAIR`, `PATCH`, `PRESERV`, `REHAB` |
| `item_has_structure` | `BRIDGE`, `STRUCTURE`, `WALL`, `VAULT`, `BEAM`, `DECK` |
| `item_has_system` | `SYSTEM`, `SYS`, `VAULT`, `CONTROLLER`, `CONTROL`, `PUMP`, `LIGHTING` |
| `item_has_electrical` | `ELECTRIC`, `ELECTRICAL`, `LIGHTING`, `CONDUIT`, `VFD`, `MOTOR`, `MCC` |
| `item_has_water` | `WATER`, `MAIN`, `IRRIGATION`, `DRAINAGE`, `CHANNEL` |
| `item_has_painting` | `PAINT`, `CLEAN AND PAINT`, `CLEAN & PAINT` |
| `item_has_project_scale_keyword` | OR of mobilization, system, electrical, water, painting — items whose price scales with overall project size rather than per-unit work. |

## 6. Project-scope features

`add_project_scope_features()` groups rows into projects using
`project_scope_key()`: `source_agency` plus the first non-null of
`contract_id` → `project_number` → `job_number`, falling back to
`letting_date | district | project_description`. These features tell the model
how big and what kind of project the line item sits inside — critical for
lump-sum and mobilization pricing.

| Feature | Description |
|---|---|
| `project_scope_item_count` | Number of line items in the project. |
| `project_scope_distinct_item_count` | Distinct `agency_item_code` values in the project. |
| `project_scope_distinct_unit_count` | Distinct normalized units in the project. |
| `project_scope_total_quantity` | Sum of all item quantities in the project. |
| `project_scope_total_log_quantity` | Sum of `log1p(quantity)` across the project (scale-robust size measure). |
| `project_scope_lump_sum_item_count` | Number of LS items in the project. |
| `project_scope_mobilization_item_count` | Number of mobilization items in the project. |
| `project_scope_each_item_count` | Number of EACH-unit items. |
| `project_scope_high_quantity_item_count` | Number of items with quantity ≥ 10,000. |
| `project_scope_same_family_item_count` | Items in the same project sharing this row's `item_family`. |
| `project_scope_same_unit_item_count` | Items in the same project sharing this row's unit. |

At prediction time, when only a single row is available,
`add_default_project_scope_features()` substitutes neutral defaults (counts of 1,
the row's own quantity/flags).

## 7. Auxiliary numeric features

| Feature | Description |
|---|---|
| `project_total_cost` | Sum of `quantity × unit_price` over all lines in the project (training); at prediction time it defaults to `estimated_total_project_cost`. |
| `log_project_total_cost` | `log1p(project_total_cost)`. |

These are in `MODEL_FEATURES` but **not** in the preprocessor's numeric list, so
they are dropped by `make_preprocessor()` (`remainder="drop"`) and never reach the
main regressor. They exist for the mobilization-share model in
`training_pipeline.py` (target = `mobilization_line_amount / project_total_cost`)
and for reporting in `predict_unit_price.py`.

## 8. Market index feature

From `market_indexes.py` (`MARKET_INDEX_FEATURES`):

| Feature | Description |
|---|---|
| `material_cost_index` | A material cost multiplier. If the caller supplies it, it's used directly. Otherwise it is backfilled from the public index CSV (`data/market/material_cost_indexes_2020_2025.csv`) by state + month, choosing the index series matched to the row's `item_family`: asphalt → PPI asphalt; concrete/sidewalk/drainage → PPI concrete; bridge/guardrail/traffic → PPI steel; earthwork → PPI diesel; everything else → PPI construction inputs. Missing values default to 1.0; final values are clipped to [0.01, 10]. Indexes are never forecast forward. |

## 9. Categorical features

All 13 are whitespace-normalized, most are uppercased
(`UPPERCASE_CATEGORICAL_FEATURES`), missing values become `"UNKNOWN"`, and they
enter the model through a 5-fold cross-validated `TargetEncoder` (each category is
replaced with a smoothed mean of the target).

| Feature | Description |
|---|---|
| `source_agency` | Agency that published the bid data (e.g. a state DOT). |
| `source_state` | State of the data source. |
| `district` | Agency district. |
| `region` | Agency region. |
| `county` | County of the project. |
| `unit_normalized` | Normalized unit of measure (LS, EACH, SY, TON, …). |
| `agency_item_code` | The agency's item/pay-item code — the strongest single identifier of what is being priced. |
| `item_code_prefix` | First 1–4 alphanumeric characters of the item code (`normalize_item_code_prefix()`). Agencies group related work under shared prefixes, so this generalizes across exact codes. |
| `item_description_clean` | Full normalized item description, target-encoded as a category. |
| `project_description_clean` | Full normalized project description. |
| `item_family` | Coarse work-type family from keyword rules (`ITEM_FAMILY_PATTERNS`), first match wins in this order: `asphalt`, `drainage`, `sidewalk`, `concrete`, `earthwork`, `guardrail`, `traffic`, `bridge`, else `other`. |
| `project_family` | Same idea for the project description (`PROJECT_FAMILY_PATTERNS`): `bridge`, `resurfacing`, `maintenance`, `safety`, `drainage`, else `other`. |
| `quantity_bucket` | The binned quantity range (see §2). |

## 10. Historical price features (`HistoricalFeatureStore`)

The heart of the feature set: statistics of past `unit_price` values for groups
the current row belongs to. Groups are keyed by `composite_key()`
(unit-separator-joined column values, missing → `"UNKNOWN"`).

### Group specs (`HISTORICAL_FEATURE_SPECS`)

| Prefix | Grouping key | Intuition |
|---|---|---|
| `hist_item_unit` | agency + item code + unit | "What has this exact item cost before?" |
| `hist_quantity_item_unit` | agency + item code + unit + quantity bucket | Same item at a similar order of quantity. |
| `hist_district_item_unit` | agency + district + item code + unit | Same item priced locally. |
| `hist_state_family_unit` | state + item family + unit | Broad family-level prices when the exact item is unseen. |
| `hist_district_family_unit` | state + district + item family + unit | Family-level prices, localized. |

### Stats per group (`HISTORICAL_GROUP_STATS` — 13 each)

| Suffix | Meaning |
|---|---|
| `_count` | Number of historical observations in the group. |
| `_mean` / `_median` | Central tendency of historical unit prices. |
| `_std` | Standard deviation (0 for singleton groups). |
| `_q10` / `_q25` / `_q75` / `_q90` | Price quantiles. |
| `_max` | Highest observed price. |
| `_iqr` | `q75 − q25`. |
| `_spread` | `q90 / q10` (safe ratio, fallback 1.0) — relative price dispersion. |
| `_cv` | `std / median` (safe ratio, fallback 0.0) — coefficient of variation. |
| `_seen` | 1.0 if the group existed in history, 0.0 if the row fell back to global stats. |

### Recent-window stats (`hist_recent_item_unit_*`)

Same key as `hist_item_unit`, but computed only over the trailing
`recent_days` (default 365) of training history. Stats: `count`, `mean`,
`median`, `q90`, `max`, `seen`. These capture current market levels vs. all-time
history.

### Derived features (`HISTORICAL_DERIVED_FEATURES`)

| Feature | Meaning |
|---|---|
| `hist_item_unit_recent_to_all_median` | Recent median ÷ all-time median — an item-specific inflation signal (fallback 1.0). |
| `hist_item_unit_recent_to_all_mean` | Same ratio for means. |
| `hist_item_unit_recent_to_all_max` | Same ratio for maxima. |
| `hist_item_unit_age_days` | Days since this item+unit was last observed (clipped ≥ 0; 9999 if never seen). Stale history should be trusted less. |

### Fallbacks and leakage control

- **Unseen groups** get global fallbacks from the full training set: means/medians/
  quantiles of all `unit_price` values; `count`/`seen`/`std`/`cv` fall back to 0,
  ratios to 1.0, age to 9999 (`_fallback_values`, `_fallback_for_column`).
- **Leakage:** `transform_time_folds()` splits training data into chronological
  folds and computes each fold's historical features only from *earlier* folds, so
  a row never sees statistics that include its own price. Test data is transformed
  with the store fitted on the full training set.
- **Baseline:** `hist_item_unit_median` is `HISTORICAL_BASELINE_FEATURE` — the
  residual-ratio models in `ml_model.py` predict the ratio of the actual price to
  this baseline, and `hist_item_unit_count` (`HISTORICAL_BASELINE_COUNT_FEATURE`)
  gates how much to trust it.

## 11. Similar-item price features (`SimilarItemPriceStore`)

For items with little or no exact history, this store finds *textually similar*
historical items. Each row is described by its **item context text** — the
concatenation of `source_agency`, `source_state`, `unit_normalized`,
`item_code_prefix`, `item_description_clean`, `item_family`, `project_family`
(`ITEM_CONTEXT_TEXT_FEATURES`), uppercased. Distinct historical contexts are
vectorized with character 3–5-gram TF-IDF and searched with cosine
`NearestNeighbors` (default 25 neighbors, minimum similarity 0.18).

| Feature | Meaning |
|---|---|
| `hist_similar_item_price_count` | Total historical observations across the matched neighbor groups. |
| `hist_similar_item_price_median` | Similarity-weighted average of neighbor group medians. |
| `hist_similar_item_price_q25` / `_q75` | Similarity-weighted quartiles. |
| `hist_similar_item_price_iqr` | Similarity-weighted IQR. |
| `hist_similar_item_price_max_similarity` | Cosine similarity of the best match (0.0 if nothing cleared the threshold — tells the model how much to trust these values). |

Rows with no sufficiently similar neighbor keep the global fallback values
(count 0, global median/quartiles, similarity 0).

## 12. Item-context embedding (`DescriptionEmbeddingTransformer`)

Applied inside `make_preprocessor()` to the same 7 item-context text columns:
word-level TF-IDF (unigrams + bigrams, English stop words, max 8,000 terms)
reduced by `TruncatedSVD` to **64 dense components**
(`item_context_embedding_01` … `item_context_embedding_64`). This gives the model
a semantic representation of the item text beyond exact-match categories, so
similar descriptions land near each other even with different item codes. If the
fitted vocabulary is too small, missing components are zero-filled.

## 13. How features enter the model (`make_preprocessor()`)

| Pipeline | Inputs | Processing |
|---|---|---|
| Numeric | `NUMERIC_FEATURES` + all historical features (120 columns) | Median imputation. |
| Categorical | 13 `CATEGORICAL_FEATURES` | Impute `"UNKNOWN"` → `TargetEncoder` (continuous target, auto smoothing, 5-fold CV). |
| Item-context embedding | 7 text columns | TF-IDF + SVD → 64 components. |
| Remainder | everything else (incl. the 2 auxiliary features) | Dropped. |

Final model input: **120 numeric + 13 target-encoded + 64 embedding = 197 columns.**

## 14. Row filtering (what counts as a training row)

`prepare_training_frame()` keeps rows that are marked `usable_for_training`, have
`price_kind` in the configured set (default `awarded_bid`, `low_bid`), a positive
finite `quantity`, `unit_price` in `[0.01, 1,000,000]`, a resolvable
`effective_date`, and a known `unit_normalized`. Rows are then sorted by
`effective_date`, and `chronological_train_test_split()` holds out the most recent
fraction (or everything after `cutoff_date`) as the test set.
