# Data provenance

Only investigate D1–D5 with relevant materials. No supporting files means all five remain unable to verify. Record commit, relative path, line range/function, run ID, sample references, hashes and artifact locations. Read only relevant files. Never import a repository, evaluate expressions, run a notebook, use pickle or invoke a build or downloaded verifier. Inspect text statically, including LaTeX table inputs and plotting declarations.

Build the chain from raw record through selection, aggregation and plot input to the printed claim. `extract_pdf.py --audit` reads Python ASTs, tabular observations in CSV/TSV, JSON arrays and JSONL objects. Wide numerical series can start with step, epoch, x, time or iteration. Long CSV, TSV, JSON-array and JSONL rows pair `step`, `epoch` or `iteration` with `score`. They form trajectories grouped by experiment, run, seed, method, dataset, version, split, checkpoint, metric and unit. Retain original order and row references. Do not count individual steps as runs. For per-run aggregates, use final-score records without a step field. Explicit records use `run_id`, `method`, `seed`, `status`, `score` and `ref` plus experiment, dataset, split, unit and metric. Preserve missing scores as null. A CSV containing sample_id and split can contribute split evidence. For custom schemas write a small independent parser for the relevant fields and preserve row numbers. No automatic source execution.

- **D1** Inspect trace edges from random generators through variables, functions and guarded branches to plot arguments or exported values. Verify the code was invoked, the output corresponds to the reported artifact, and the axis represents measured data. Initialization, bootstrap intervals, random examples, display jitter and disclosed simulation are controls. An unreachable fallback or imported random library alone proves nothing.
- **D2** Follow literal arrays, placeholders and substitutions back to logs. Compare exact order, units, rounding, aggregation and conditions. A literal matching recorded values is compatible with manual transcription. Confirm provenance before labeling a discrepancy. Unsupported hardcoded numbers alone remain unverified.
- **D3** Independently compute from complete, aligned records. Record numerators, denominators, failure treatment, uncertainty, example rows and differences. Reconcile repeated IDs, interrupted jobs and resumed checkpoints first. For a curve, compare raw steps to drawing inputs, smoothed series and final vertices separately. A missing score is never silently zero.
- **D4** Review filtering, clipping, replacement, truncation, rolling averages, interpolation and smoothing. Recompute before and after with the same statistical unit. Compare processing across methods. Inspect guards around each fallback. Static traces cover a bounded subset of Python, so trace dynamic loading, other languages and branch selection manually.
- **D5** Compare all available runs with identifiers actually included. Look for best-only reporting, excluded failures and denominator changes. Recompute the declared statistic for the full and selected sets. Distinguish explicitly reported best-of-N, disclosed exclusions and multiple restarts of one run. Preserve unobserved or ambiguous cases.

Example input for a reviewer-aligned subset follows. An omitted failed trial with missing score remains missing until the protocol establishes its contribution.

```json
{
  "runs":[
    {"run_id":"a","method":"M","score":0.76,"seed":5,"ref":"eval.csv:2"},
    {"run_id":"b","method":"M","score":null,"status":"failed","seed":6,"ref":"eval.csv:3"}
  ],
  "experiments":[
    {"method":"M","reported":"0.76","aggregation":"mean","counts":{"runs":2,"seeds":2},
     "included_ids":["a"],"ref":"p.5 Table 3, M"}
  ]
}
```

Use `aggregation` of `mean`, `total` or `best` with a verified `direction` for best. Specify `disclosure` only after checking the publication. Read `evidence/records.json` for trace paths, sample references, per-method counts and unresolved checks. Never use a post-publication correction as proof of the original file's contents or creation date.

For a pointwise D3 check, identify the measured CSV series and the plotted target by their first-pass IDs. Align the unit, split, checkpoint, metric and version. For a restricted figure, the audit accepts only the source series specifically linked via the review to an observed target in that panel. These records stay separate in `extracted/curves.json` under `record_inputs`. Use `series_context` to set the same `source` only when this provenance is established. In the locally authored review supply an entry such as the following.

```json
{"experiments":[{"ref":"p.6 Figure 3, stated moving average",
 "trajectory":{"members":["run-a","run-b"],"aggregation":"mean",
 "target":"plotted-mean","transform":{"kind":"ewma","alpha":0.2}},
 "disclosure":"Caption specifies EWMA of the run mean, initialized from the first point."}]}
```

Choose `single`, `mean` or `weighted_mean` with explicit `weights` for the last. Supported transforms are `none`, `ewma` starting at the first value, `trailing_mean` with a prefix-normalized `window`, and `clip` with `low` and `high`. Declare parameters from the source before inspecting residuals. D3 compares every observed step and D4 compares errors before and after processing. A partial grid is unresolved. Retain source ordinals, per-step differences, extraction bounds and the plotted comparison. Reconcile missing steps independently.
