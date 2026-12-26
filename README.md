# Budgeted Semantic Verification with Finite-Sample Risk Control for Hallucination Detection in RAG

A research implementation of a budget-aware semantic verification framework for detecting hallucinations in Retrieval-Augmented Generation (RAG) systems.

## Overview

Retrieval-Augmented Generation systems can generate responses containing unsupported or contradictory information, even when relevant evidence is available.

This project implements a multi-stage verification framework that combines a lightweight hallucination detector, selective Natural Language Inference (NLI), and statistical risk control to balance computational efficiency and response reliability.

## Key Features

- Source-disjoint dataset partitioning to prevent data leakage.
- Lightweight TF-IDF and evidence-aware hallucination scoring.
- Logistic regression with Platt calibration.
- DeBERTa-based Natural Language Inference.
- Budget-aware uncertainty routing.
- Logistic regression-based score fusion.
- Split Fixed-Sequence Testing (Split-FST).
- Clopper-Pearson upper confidence bounds.
- Source-level cluster bootstrap.
- Multi-seed robustness evaluation.
- CPU and GPU latency benchmarking.
- Interactive Streamlit verification dashboard.

## System Architecture

```mermaid
flowchart TD
    A[Retrieved Context and Generated Response] --> B[Cheap Hallucination Scorer]
    B --> C[Uncertainty-Based Routing]
    C --> D{NLI Required?}
    D -->|Yes| E[DeBERTa NLI Verifier]
    E --> F[Logistic Fusion]
    D -->|No| G[Cheap Score]
    F --> H[Final Score]
    G --> H
    H --> I[Risk-Controlled Acceptance Gate]
    I -->|Accept| J[Release Response]
    I -->|Review| K[Human Review]
```

## Dataset

The project uses the RAGTruth benchmark.

Dataset repository:
https://github.com/ParticleMedia/RAGTruth

After quality filtering:

| Parameter | Value |
|---|---:|
| Responses | 17,617 |
| Unique sources | 2,965 |
| Official test responses | 2,675 |
| Official test sources | 450 |

The dataset includes three task types:

- Question Answering (QA)
- Summarization (Summary)
- Data-to-Text Generation (Data2txt)

All training partitions are source-disjoint, and the official test split is preserved.

## Technology Stack

- Python
- NumPy and Pandas
- Scikit-learn
- SciPy
- PyTorch
- Hugging Face Transformers
- Matplotlib
- Streamlit
- Google Colab with NVIDIA T4 GPU

## Installation

Clone the repository:

```bash
git clone https://github.com/ahr1223/Budgeted-Semantic-Verification.git
cd Budgeted-Semantic-Verification
```

Install the dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Download RAGTruth:

```bash
git clone https://github.com/ParticleMedia/RAGTruth.git data/raw/RAGTruth
```

For GPU experiments, use a CUDA-enabled PyTorch environment.

## Reproducing the Experiments

### Phase 1: Data Preparation

```bash
python -m bsv.prepare --raw-dir data/raw/RAGTruth/dataset
```

### Phase 2: Cheap Scorer

```bash
python -m bsv.train_cheap
```

### Phase 3: NLI Verification

Run using an NVIDIA T4 GPU:

```bash
python -m bsv.nli
```

Model:

`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`

### Phase 4: Routing and Fusion

```bash
python -m bsv.fusion
```

### Phase 5: Risk Control

```bash
python -m bsv.risk_control --quantiles 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.00
```

### Phase 6: Experiments

```bash
python -m bsv.benchmark
python -m bsv.benchmark --gpu --output-dir artifacts/latency/t4_seed42

python -m bsv.experiments --latency-file artifacts/latency/t4_seed42/gpu_latency.csv --output-dir artifacts/experiments/seed42_with_latency

python -m bsv.paper_compare --dir artifacts/experiments/seed42_with_latency

python -m bsv.multiseed
```

GPU-based commands should be executed using the compatible T4 runtime. Reuse completed artifacts where available. Experiment commands requiring an empty output directory should be pointed at a new directory when rerunning.

### Phase 7: Streamlit Demo

```bash
python -m streamlit run demo/app.py
```

Open:

http://localhost:8501

The application displays:

- Cheap hallucination probability
- NLI routing decision
- Semantic verification score
- Final fused score
- Calibrated acceptance threshold
- Accept or human review decision

The trained artifacts must be generated before starting the application.

For CPU-only execution, select a 0% NLI budget.

## Experimental Results

### AUROC Comparison

| NLI Budget | Paper | Reproduced Result |
|---:|---:|---:|
| 0% | 0.8540 | 0.8537 |
| 10% | 0.8554 | 0.8552 |
| 20% | 0.8574 | 0.8561 |
| 30% | 0.8597 | 0.8565 |
| 40% | 0.8608 | 0.8582 |
| 60% | 0.8597 | 0.8599 |
| 100% | 0.8609 | 0.8604 |

### Five-Seed Robustness Evaluation

Configuration: B = 40%, alpha = 0.15, seeds 42–46.

| Metric | Paper | Reproduced Result |
|---|---:|---:|
| Mean test risk | 5.73% | 6.78% |
| Risk standard deviation | 1.39% | 1.12% |
| Mean coverage | 26.82% | 27.58% |
| Coverage standard deviation | 5.68% | 8.36% |
| Runs meeting the observed risk target | 5/5 | 5/5 |

### Cluster Bootstrap

- Test sources: 450
- Bootstrap resamples: 1,000
- AUROC improvement: +0.004493
- 95% bootstrap confidence interval: [0.002043, 0.006912]

### CPU Latency

Measured using 50 queries and one CPU thread:

| Metric | Latency |
|---|---:|
| Mean | 2.61 ms |
| Median | 2.54 ms |
| P95 | 3.81 ms |

GPU latency measurements are recorded in the generated benchmark CSV.

## Implementation Assumptions and Limitations

Implementation assumptions for the 23 evidence features, NLI fusion variants, source partitioning, and threshold grid are documented in `docs/assumptions.md`.

Genuinely unavailable NLI evidence is retained without inventing a score. Routed responses without valid semantic evidence are sent to human review.

The Clopper-Pearson procedure follows the paper's row-level calibration method. Source-level dependence and online routing assumptions limit the interpretation of unconditional finite-sample guarantees.

The model can produce false positives and false negatives. Results are reported from actual experimental runs, and the official test set is not used for training or threshold selection.

## Testing

```bash
python -m unittest discover -s tests -v
```

## Applications

- Enterprise RAG chatbots
- Knowledge-base assistants
- Educational question-answering systems
- Customer support automation
- Human-in-the-loop AI verification

## Acknowledgments

- RAGTruth benchmark
- Hugging Face
- Scikit-learn
- PyTorch
- Department of Computer Science and Engineering (Artificial Intelligence), KIET

## Research Project

Budgeted Semantic Verification with Finite-Sample Risk Control for Hallucination Detection in RAG.