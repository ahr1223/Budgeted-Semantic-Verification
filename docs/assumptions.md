# Assumptions and approval gates

Phase 1 choices implemented and disclosed:
- Quality filter is exactly `quality == "good"`.
- QA context comes only from passages, not the question or instruction prompt.
- Data2txt context is JSON serialized with Unicode and original key order (not Python repr or a natural-language field flattening).
- Source IDs sorted as strings before the first split. Two task-stratified sklearn train_test_split calls with seed 42; the final 25/75 source-only split uses the same seed, rounds 25% of 378 up to 95 and does not introduce a new stratification rule. No labels used for membership.
- Original manifests would be the right way to reproduce exact row counts, if the authors can provide them. No search over source order, seeds or stratification to match numbers.

## Proposed assumption A — 23 evidence features (awaiting approval)

Tokenize alphanumeric words, lower-case for lexical overlap, retaining surface case for capitalized entities. Use response-only word 1/2-gram TF-IDF (max_features=3000), fitting vocabulary and scaling on Model-Fit only. Use a deterministic sentence splitter and population standard deviation. For fractions with zero denominator, return 0 (including empty n-gram sets). Proposed exact features:

1. Response word count
2. Context word count
3. Response character count
4. Context character count
5. Response/context word-count ratio (denominator at least 1)
6. Response sentence count
7. Mean response sentence word count
8. Maximum response sentence word count
9. Standard deviation of response sentence word count
10. Minimum response sentence word count
11. Jaccard similarity of distinct lower-cased word token sets
12. Unigram response recall (fraction of distinct response unigrams found in context)
13. Bigram response recall (same for bigrams)
14. Trigram response recall (same for trigrams)
15. Number mentions in response (numeric regex including decimals, comma-grouped numbers and percentages)
16. Unsupported number mentions (response mentions absent from context, normalized by removing grouping commas)
17. Unsupported-number fraction (16 / 15)
18. Capitalized entity mentions (heuristic contiguous title-case or all-capital tokens, excluding solitary sentence-initial capitalized tokens; not a learned NER model)
19. Unsupported capitalized entity mentions (case-insensitive exact normalized phrase absent from context)
20. Unsupported-capitalized-entity fraction (19 / 18)
21. QA binary indicator
22. Summary binary indicator
23. Data2txt binary indicator

Counts count mentions including repeats, overlap features use sets. The response TF-IDF plus deterministic evidence features forms the input. Standardize evidence columns using Model-Fit only; no learned transformation uses a held-out partition. Platt calibration should use only Policy-Fit's cheap decision scores and labels, without class balancing for the calibration logistic fit.

## Proposed assumption B — NLI variants (awaiting approval)

For each eligible sentence, let e_k be maximum entailment across chunks. Let c_k be contradiction probability from the same best-entailment chunk (stable first-chunk tie break).

- Min risk: 1 - min(e_k), exactly as described in the paper.
- Mean risk: 1 - mean(e_k).
- Multi-Signal vector: min risk, mean risk, fraction of sentences with e_k below 0.5, and mean c_k.
- NLI-only Min: raw min risk. NLI-only Multi-Signal: logistic regression on standardized multi-signal features fit on fusion-fit.
- Fusion Min: standardized cheap log-odds plus min risk, logistic regression fit on fusion-fit.
- Fusion Mean: standardized cheap log-odds plus mean risk, logistic regression fit on fusion-fit.
- Fusion Multi-Signal: standardized cheap log-odds plus the four NLI signals, fit on fusion-fit.

These are new definitions, not claimed to be the authors' exact implementation. Phase 3 will also need an approved policy for no eligible sentence or failed/empty NLI evidence (recommend routing to human review rather than inventing a score).

## Proposed assumption C — threshold grid (awaiting approval)

For each fixed budget and score variant, use quantiles of fusion-fit final scores at 10%, 15%, 20%, ..., 100% (linear interpolation); sort unique thresholds ascending. The grid is selected before observing calibration labels or scores. For each alpha, evaluate one-sided CP UCB at delta=0.05 on risk-calibration; stop at the first violation. If the first threshold fails, return no threshold. Do not skip failing thresholds or change grid start/spacing based on risk-calibration/test outcomes. The 10% starting quantile is a pre-specified design choice, not reconstructed from Table IV.

## Clarifications needed before later phases

- Table II describes five-fold source-grouped OOF on Policy-Val, but the paper's deployed combiner/grid are trained on fusion-fit only. Recommend five-fold source-grouped OOF on fusion-fit for model selection, and optionally present Policy-Val OOF as a separate retrospective diagnostic only, never as a selection signal or to redefine the calibration procedure. This changes the Table II validation protocol; approve before Phase 4/6.
- The paper presents different full-fusion numbers in Table II and Table III. Treat each protocol separately and report real measured differences, never adjust scores.
- Primary CP row-level UCB reproduces the paper's method but exact binomial coverage assumes suitable independent accepted outcomes with a fixed score map. Six LLM responses share a source, so source-level splitting and cluster bootstrap do not restore binomial validity. Batch top-B sorting also makes acceptance depend on other responses. Describe the resulting bounds as paper-method empirical CP bounds; do not claim an unconditional finite-sample guarantee. A separate source-level/risk-control sensitivity analysis with a frozen routing rule should be considered in Phase 5.
- Online routing per user specification uses a percentile of uncertainty on Policy-Val, while batch calibration uses top-B batch routing. This can change the acceptance map/distribution. Saved batch thresholds may be displayed in the demo as the paper-method thresholds, but do not claim an online risk guarantee unless that fixed online rule is recalibrated on independent data. No calibration labels should be used for tuning.
- For multiple alpha/budget choices, delta=0.05 is the per-fixed-procedure tolerance, not a simultaneous guarantee across every configuration.
