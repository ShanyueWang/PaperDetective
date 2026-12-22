# Table forensics

Use `check_tables.py INDEX [ALIGNMENT.json] --out-dir DIR`. Preserve values as strings. Never infer sample count from decimal places. A table has `id`, `doc_id`, `page`, `label`, `role`, `columns` and `rows`. The current article is `primary`. Its cited source is `original` or `comparison`. Give each metric a unique `key` including dataset, split and statistic. Use `direction` of `max` or `min` only when verified. `unit` may be `%` or `fraction`. Fractions become percentage points. No implicit conversion between unknown units. Numeric cells can be objects with `raw`, `unit`, `bold`, `exact` and `bbox`. Reserve exact for literal counts. Missing data stay null.

```json
{
  "tables": [{
    "id": "comparison-t2", "doc_id": "reference", "role": "original", "page": 8,
    "label": "Table 2", "conditions": {"split": "test", "checkpoint": "final"},
    "columns": [{"name":"Error ↓","key":"error","direction":"min","unit":"%"}],
    "rows": [{"name":"Base","cells":[{"raw":"8.12 ± 0.24%","bold":true}]}]
  }],
  "calculations": [{
    "ref":"Table 2, combined error", "kind":"weighted_mean",
    "values":["8.12","8.41"], "weights":[40,60], "reported":"8.29"
  }]
}
```

- **T1** Recompute `mean`, `weighted_mean`, `total`, `sample_std`, `population_std`, `delta`, `relative_percent` and `percentage_points`. Changes take [old, new]. Relative improvement divides by the old value, a point difference subtracts percentages. Specify `direction` for loss. For a decimal step h take the closed interval v ± h/2. Propagate weighted absolute radii. For SD bound changes by the Euclidean norm of radii divided by √(n − ddof). Use ratio corners only with a positive denominator. Do not treat reported uncertainty as rounding. A named aggregate may specify `aggregate` with `kind`, `columns` and `weights` in column metadata. Confirm that the mean is actually over those columns, hold the comparison group fixed, and verify boldface conventions before adjudicating.
- **T2** Inspect identical normalized rows under distinct names. Compare effective counts, null and incompatible keys, and source identifiers. Repeated rows of the same baseline and correctly attributed common numbers are ordinary.
- **T3** Intersect the feasible intervals for each y − x. A nonzero common interval is a lead. Review per-column residuals, order, alignment, constant outcomes, evaluation changes and permitted offsets.
- **T4** Fit y = ax + b on the first three quarters of aligned columns with at least three training points. Reserve the suffix. Compare all residuals with |a|rₓ + rᵧ plus any declared tolerance. A mere unit conversion or two points never suffice.
- **T5** Remove the tested method. For each eligible column record all remaining winners and compute signed advantage using its optimization direction. Check a common positive advantage and the actual winning rows. Inspect ceiling effects and ties.
- **T6** Locate the primary baseline in its original paper. Match row by `method` alias only when identity is established. Record shared settings and differences, citation vs re-evaluation, versions and errata. With a majority unchanged, restore altered values one at a time and jointly. Check winners and ties, then whether the paper's ranking claim still holds. A disclosed rerun, different protocol or superseding correction is a control. Missing direction prevents a ranking conclusion. Do not count a derived summary as another independent observation.
- **T7** Link diagram, text and appendix to the same condition key. Supply `claims` with `kind` equal to `cell`, `best` or `all_best`, `ref`, `table`, `row`, and `column` plus `value` for a single value. For `all_best`, use `columns` to specify the tasks in scope. By default exclude aggregate columns. Use `best` for a separate claim about the mean. Add `strict` when a tie contradicts the wording. A different split, best checkpoint or model revision can reconcile printed differences.

`--min-cols 4` requires enough data for a meaningful pattern and one validation column. At least three distinct values on each side screen low-information rows. `--match-ratio 0.75` prioritizes mostly identical rows without treating a single match as evidence. `--tolerance 0` adds no arbitrary slack to propagated bounds. These are screening choices, never a probability estimate. Report changes to defaults and skipped pairs when exceeding `--max-pairs`.
