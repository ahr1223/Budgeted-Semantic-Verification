# Budgeted Semantic Verification with Finite-Sample Risk Control

Research reproduction — **Phase 1: repository and RAGTruth data**. No fitted model, AUROC, latency or risk claims yet. The remaining phases will be implemented after approval and verification of each previous phase.

## Quick start

Python 3.11+; Phase 1 is CPU-only. A Colab/Kaggle T4 is needed only from Phase 3.

Extract the ZIP and open a terminal in the `budgeted-semantic-verification` directory. On Windows use PowerShell or your IDE terminal; on Linux/Colab use the shell.

```bash
python -m pip install -e .
git clone https://github.com/ParticleMedia/RAGTruth.git data/raw/RAGTruth
python -m unittest discover -s tests -v
python -m bsv.prepare --raw-dir data/raw/RAGTruth/dataset --output-dir data/processed/seed42
```

If dependencies are already installed, set `PYTHONPATH=src` on Linux/macOS, or `$env:PYTHONPATH="src"` on PowerShell to run without installing the package. On Colab, upload/extract the ZIP, change to the extracted project root using `%cd`, then run the above shell commands with `!` or use a `%%bash` cell. No GPU or API keys are required.

If you already have the two original JSONL files, place them side by side in a directory and pass that directory via `--raw-dir`. No need to clone again. Do not feed in a previously filtered CSV.

Upstream file identities checked through GitHub (these are **Git blob SHA-1**, not SHA-256):
```bash
git -C data/raw/RAGTruth hash-object dataset/response.jsonl
git -C data/raw/RAGTruth hash-object dataset/source_info.jsonl
git -C data/raw/RAGTruth rev-parse HEAD
```
The audited blob identities are in `docs/phase1_audit.json`. The preprocessing command writes SHA-256 digests of your exact local raw files in `provenance.json`. If the blob IDs differ, tell us; do not change the filtering rule to manufacture the desired counts.

## What happens in Phase 1?

1. Load both JSONL files, check unique IDs and valid source references, reject any train/test source overlap even for discarded rows.
2. Keep only responses with `quality == "good"`. Use the original official `train` / `test` flag. No official test row is reassigned.
3. Make `y=1` for any annotated hallucination span and `y_strict=1` for any span not marked `implicit_true: true`. Missing flag means false; strict positives are a subset of primary positives.
4. Build the actual evidence context from RAGTruth's task-specific schema:
   - QA: `source_info.passages`; save the question separately.
   - Summary: `source_info` article text.
   - Data2txt: serialize the nested `source_info` object into JSON preserving original key order and field names.
   - Do not silently use an empty context or include generation prompts/labels in the evidence.
5. Sort unique training source IDs lexicographically, split with scikit-learn and seed 42: Model-Fit 1,760, remaining 755; Policy-Fit 377, Policy-Val 378, with task stratification at both steps. Divide Policy-Val at source level (95 fusion-fit, 283 risk-calibration) using seeded random splitting without additional stratification. These are explicit reproducibility choices where the paper omits exact ordering/algorithm details.
6. Run invariant checks, save one file for each of the five mutually exclusive partitions and a source-level manifest; print the observed counts and paper-reference differences. All paper counts are reference data only, never substituted into observed output.

## Outputs

```text
data/processed/seed42/
├── model_fit.jsonl          # train cheap scorer
├── policy_fit.jsonl         # fit Platt calibration
├── fusion_fit.jsonl         # fit tau, fusion, threshold grid
├── risk_calibration.jsonl   # evaluate fixed-sequence thresholds
├── test.jsonl               # final evaluation; never train or tune
├── source_manifest.csv      # source_id, task, official split, partition
├── response_manifest.csv
├── split_summary.json
├── paper_comparison.csv
└── provenance.json
```

Each processed response has `id`, `source_id`, `official_split`, `partition`, `model`, `task_type`, `context`, `question`, `source` (dataset origin), `response`, `y`, and `y_strict`. Future model predictors must consume only context, response and task_type; IDs, source origin, model, official split, partition and labels are not features. Labels are targets only.

Policy-Val is the union of fusion-fit and risk-calibration, not a sixth mutually exclusive partition. Source IDs are stored as strings to preserve their identity. Each source may have fewer than six responses after quality filtering; do not resample or drop additional rows.

The command refuses to write into a nonempty output directory. For another seed, specify both the seed and a different output directory (do not overwrite a previous run):

```bash
python -m bsv.prepare --raw-dir data/raw/RAGTruth/dataset --seed 43 --output-dir data/processed/seed43
```

Raw and generated data are gitignored. `configs/phase1.json` holds the intended split sizes and the paper's reported reference values. Count mismatches in the full retained population or official test set abort publication of processed data; differences in train/validation **row counts** are documented, not forced to match.

## Verification performed during preparation

`docs/phase1_audit.json` records an actual metadata audit: all 17,790 response and 2,965 source records fetched using the GitHub connector, then the same Python splitting and summary functions executed over metadata, with no text copied into the deliverable. This is **not** evidence that the full Python raw-text CLI has already been run on the complete corpus. The full ingestion, output files and boundary cases were exercised with synthetic fixtures in unit tests. Run the quick-start commands with the real dataset on your machine to confirm full preprocessing.

The audited filter, official test counts and source counts match the paper. The training row counts and positive percentages differ; exact original source manifests, split order and original software versions are not supplied in the paper. No threshold or model fitting has been done.

## Remaining phases (not yet implemented)

- Phase 2: TF-IDF, 23 evidence features, logistic regression, independent Platt calibration.
- Phase 3: sentence/chunk NLI on T4, FP16, checkpointed scoring cache.
- Phase 4: tau selection, routing, logistic fusion and comparators.
- Phase 5: Clopper–Pearson bound, fixed-sequence testing and bound unit tests.
- Phase 6: all tables/figures, source-cluster bootstrap, multiple seeds, subgroup/strict-label diagnostics and measured latency.
- Phase 7: Streamlit demo and final reproduction documentation.

See `docs/assumptions.md` for proposed definitions requiring approval, plus scientific caveats. Reference numbers are used only to compare against observations.
