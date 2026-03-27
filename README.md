# LSD-Detector

**Language, Sentiment & Discourse Detector** — A multi-task turn detector for LiveKit voice agents with language identification and emotion tagging, optimized for Indic languages.

![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-Apache%202.0-green)
![Tests](https://img.shields.io/badge/tests-50%20passing-brightgreen)

---

## Problem Statement

LiveKit's [default turn detector](https://github.com/livekit/agents/tree/main/livekit-plugins/livekit-plugins-turn-detector) uses a fine-tuned Qwen2.5-0.5B model to predict End-of-Utterance (EOU) probability. While effective for English conversations, it has significant limitations for the Indian market:

1. **No language detection** — In India, users switch between languages mid-conversation (Hindi to English, Tamil to Tanglish). Without knowing the language, downstream systems (TTS, LLM routing, ASR) operate blind.
2. **No emotion awareness** — Voice agents that can't detect frustration, happiness, or confusion miss critical signals for escalation, tone adjustment, and experience quality.
3. **Poor Indic language support** — The multilingual model covers only 14 languages, with Hindi being the sole Indic language. Bengali (230M speakers), Tamil (80M), Telugu (83M), Kannada (45M), and others are unsupported.
4. **No code-mixing support** — Over 350M Indians speak "Hinglish" (Hindi-English mix) daily. Code-mixing between Indic languages and English is the norm, not the exception. Current models have no concept of this.
5. **Single-output limitation** — Returns only a float (EOU probability). No structured metadata about the conversation turn.

These gaps make it impractical for production voice agents targeting Indian users, where multilingual, code-mixed conversations are the default.

---

## Solution

LSD-Detector extends LiveKit's turn detector to simultaneously predict three things from a **single forward pass**:

| Task | Output | Classes |
|------|--------|---------|
| **End-of-Utterance (EOU)** | Probability (0.0-1.0) | Binary |
| **Language Identification (LID)** | BCP 47 tag + confidence | 25 classes |
| **Emotion Detection** | Emotion tag + confidence | 7 classes |

**Key properties:**
- **Drop-in compatible** — `IndicModel()` satisfies LiveKit's `_TurnDetector` protocol
- **Single forward pass** — All 3 predictions at zero additional latency
- **25 language classes** — 12 Indic languages + 7 code-mixed variants + English + other
- **< 160ms latency** — INT8 quantized ONNX, CPU-only inference
- **Partial supervision** — Train with datasets that have different label subsets

---

## Architecture

```
Input: Conversation history (last 6 turns, 128 tokens max)
                    |
                    v
    ┌───────────────────────────────┐
    │   Qwen2.5-0.5B-Instruct      │
    │   (LoRA fine-tuned encoder)   │
    │   896-dim hidden states       │
    └───────────┬───────────────────┘
                |
        hidden_states [batch, seq_len, 896]
                |
    ┌───────────┼───────────────────┐
    |           |                   |
    v           v                   v
 Last Token   Mean Pool         Last Token
    |           |                   |
    v           v                   v
┌─────────┐ ┌─────────┐     ┌─────────────┐
│ EOU Head│ │ LID Head│     │Emotion Head │
│ 896→256 │ │ 896→256 │     │  896→256    │
│  →1     │ │  →25    │     │   →7        │
│ sigmoid │ │ softmax │     │  softmax    │
└────┬────┘ └────┬────┘     └──────┬──────┘
     |           |                 |
     v           v                 v
  P(EOU)    Language Tag      Emotion Tag
  0.0-1.0   "hi-IN" 0.94    "neutral" 0.87
```

### Design decisions

- **Mean pooling for LID** — Language identity is distributed across the entire utterance, not concentrated at the end. Mean pooling captures this global signal.
- **Last-token for EOU and Emotion** — End-of-turn and emotional tone are most strongly expressed in the final segment. This matches LiveKit's original approach for EOU.
- **Two-layer MLP heads** — Each head is `Linear(896, 256) → GELU → Dropout → Linear(256, N)`. Adds < 1ms to inference.
- **Qwen2.5-0.5B base** — Matches LiveKit's model choice for ecosystem compatibility. 496M parameters, 896-dim hidden states, 30 transformer layers.

### Model size

| Component | Full Precision | INT8 Quantized |
|-----------|---------------|----------------|
| Encoder (Qwen2.5-0.5B) | 1,885 MB | 474 MB |
| EOU Head | 0.2 MB | 0.2 MB |
| LID Head | 0.2 MB | 0.2 MB |
| Emotion Head | 0.2 MB | 0.2 MB |
| **Total** | **1,886 MB** | **475 MB** |

---

## Supported Languages

### Native Script Languages (17)

| Tag | Language | Script | Speakers |
|-----|----------|--------|----------|
| `en-US` | American English | Latin | 330M+ |
| `en-IN` | Indian English | Latin | 130M+ |
| `hi-IN` | Hindi | Devanagari | 600M+ |
| `bn-IN` | Bengali | Bengali | 230M+ |
| `ta-IN` | Tamil | Tamil | 80M+ |
| `te-IN` | Telugu | Telugu | 83M+ |
| `kn-IN` | Kannada | Kannada | 45M+ |
| `ml-IN` | Malayalam | Malayalam | 38M+ |
| `mr-IN` | Marathi | Devanagari | 83M+ |
| `gu-IN` | Gujarati | Gujarati | 56M+ |
| `pa-IN` | Punjabi | Gurmukhi | 113M+ |
| `or-IN` | Odia | Odia | 38M+ |
| `as-IN` | Assamese | Assamese | 15M+ |
| `ur-IN` | Urdu | Nastaliq | 70M+ |
| `sd-IN` | Sindhi | Devanagari/Arabic | 25M+ |
| `ne-NP` | Nepali | Devanagari | 16M+ |
| `si-LK` | Sinhala | Sinhala | 17M+ |

### Code-Mixed Variants (7)

| Tag | Name | Example |
|-----|------|---------|
| `hi-EN` | Hinglish | "bhai mujhe ek coffee chahiye, large wala please" |
| `bn-EN` | Banglish | "ami actually office theke late return korbo today" |
| `ta-EN` | Tanglish | "naan tomorrow office ku late ah varuvein" |
| `te-EN` | Tenglish | Telugu + English romanized mix |
| `kn-EN` | Kanglish | Kannada + English romanized mix |
| `ml-EN` | Manglish | Malayalam + English romanized mix |
| `mr-EN` | Marathlish | Marathi + English romanized mix |

Plus `other` as a catch-all (25 classes total).

### Emotions (7)

`neutral` | `happy` | `sad` | `angry` | `surprised` | `fearful` | `disgusted`

---

## Quick Start

### Installation

```bash
pip install -e .
```

### As a LiveKit turn detector (drop-in replacement)

```python
from livekit.plugins.lsd_detector import IndicModel

agent = VoiceAgent(
    turn_detection=IndicModel(),
    stt=YourSTT(),
    llm=YourLLM(),
    tts=YourTTS(),
)
```

This is fully compatible with LiveKit's `_TurnDetector` protocol. The agent will use LSD-detector for turn-taking decisions without any code changes.

### For full predictions (language + emotion)

```python
from livekit.plugins.lsd_detector import IndicModel

lsd = IndicModel()

# From a LiveKit ChatContext or a list of message dicts
chat_ctx = [
    {"role": "user", "content": "namaste, aaj ka mausam kaisa hai"},
    {"role": "assistant", "content": "namaste! aaj thoda garmi hai"},
    {"role": "user", "content": "accha theek hai"},
]

prediction = await lsd.predict_full(chat_ctx)

print(prediction.eou_probability)    # 0.85
print(prediction.language)           # "hi-IN"
print(prediction.language_confidence) # 0.94
print(prediction.emotion)            # "neutral"
print(prediction.emotion_confidence)  # 0.87
print(prediction.duration_ms)         # 45.3
```

### With custom threshold

```python
lsd = IndicModel(unlikely_threshold=0.4)  # More aggressive turn-taking
```

---

## Data Preparation

### Data sources

| Task | Dataset | Languages | Size |
|------|---------|-----------|------|
| EOU | IndicVoices (AI4Bharat) | 22 Indic languages | 7,348 hours |
| EOU | Synthetic turn boundaries | All 25 classes | Generated |
| LID | IndicNLP Corpus | 12 Indic languages | Millions of sentences |
| LID | GLUECoS | Hindi-English, Spanish-English | 11 datasets |
| LID | Dakshina | Romanized Indic text | 12 languages |
| LID | PHINC / HingCorpus | Hinglish | 13K+ sentences |
| Emotion | EmoInHindi | Hindi | 44,247 utterances |
| Emotion | SemEval | English | Varies |

### Synthetic data generator

For pipeline testing and bootstrapping, we provide a synthetic data generator that creates realistic multi-turn conversations across all 25 languages with emotion labels:

```bash
cd training/data
python generate_synthetic.py \
    --output-train generated_train.jsonl \
    --output-eval generated_eval.jsonl \
    --train-size 5000 \
    --eval-size 1000
```

This produces balanced datasets with:
- Positive EOU examples (complete utterances at turn boundaries)
- Negative EOU examples (truncated at 30%, 50%, 70%)
- Language labels for all examples
- Emotion labels for complete utterances

### Unified training format

All datasets are merged into a single JSONL format:

```json
{
  "input_ids": [1, 49152, 234, ...],
  "attention_mask": [1, 1, 1, ...],
  "eou_label": 1,
  "lid_label": 3,
  "emotion_label": 0,
  "task_mask": [1, 1, 1]
}
```

The `task_mask` field enables **partial supervision** — different examples can have different label subsets. An EOU-only dataset would have `task_mask: [1, 0, 0]`, meaning only the EOU loss is computed for those examples.

### Data preparation scripts

```
training/data/
├── prepare_eou.py         # Conversation → EOU pos/neg examples
├── prepare_lid.py         # IndicNLP/GLUECoS/Dakshina → LID examples
├── prepare_emotion.py     # EmoInHindi/SemEval → emotion examples
├── prepare_codemix.py     # Hinglish/Banglish augmentation
├── merge_datasets.py      # Merge all → unified JSONL with task_mask
├── chat_template.py       # Qwen2.5 chat template formatting
└── generate_synthetic.py  # Synthetic data for all languages
```

---

## Training Process

### Multi-task model with LoRA

We fine-tune Qwen2.5-0.5B-Instruct using **LoRA adapters** on the encoder, keeping the base weights frozen. Three lightweight classification heads are trained from scratch.

**LoRA configuration:**
- Rank: 16, Alpha: 32, Dropout: 0.05
- Target modules: All attention projections (`q/k/v/o_proj`) and MLP projections (`gate/up/down_proj`)
- Trainable parameters: ~2.2M (0.44% of total 496M)

### Uncertainty-weighted multi-task loss

We use the homoscedastic uncertainty weighting approach from [Kendall et al., 2018](https://arxiv.org/abs/1705.07115) to automatically balance the three tasks:

```
L = (1 / 2*sigma_eou^2) * L_eou + (1 / 2*sigma_lid^2) * L_lid + (1 / 2*sigma_emo^2) * L_emo
    + log(sigma_eou) + log(sigma_lid) + log(sigma_emo)
```

Where:
- `L_eou` = Binary cross-entropy (EOU detection)
- `L_lid` = Cross-entropy (language identification, 25 classes)
- `L_emo` = Cross-entropy (emotion detection, 7 classes)
- `sigma` values are **learned during training** — the model automatically discovers the right task weighting

This is superior to fixed task weights because:
- Tasks with higher noise get lower weight automatically
- No manual hyperparameter tuning for loss balance
- The regularization terms (`log(sigma)`) prevent any task from being ignored

### Training hyperparameters

| Parameter | Value |
|-----------|-------|
| Base model | Qwen2.5-0.5B-Instruct |
| Max sequence length | 128 tokens |
| Batch size | 64 |
| Learning rate (LoRA) | 2e-4 |
| Learning rate (heads) | 5e-4 (2.5x) |
| Weight decay | 0.01 |
| Warmup ratio | 6% |
| Epochs | 5 |
| Gradient accumulation | 4 steps |
| Precision | FP16 mixed |
| Max gradient norm | 1.0 |

### Running training

```bash
# Install training dependencies
make install-training

# Generate synthetic data (for testing pipeline)
cd training/data && python generate_synthetic.py

# Train
make train

# Or with custom config
cd training && python train.py \
    --config configs/multitask_lora.yaml \
    --train-data data/merged_train.jsonl \
    --eval-data data/merged_eval.jsonl
```

Training is tracked with [Weights & Biases](https://wandb.ai). Set `WANDB_PROJECT=lsd-detector` to enable.

### Smoke test results

A smoke test (1 epoch, reduced config) on synthetic data demonstrated the pipeline works end-to-end:

- **Train loss**: 1.84 → 0.16 (91% reduction in 1 epoch)
- **Duration**: ~47 minutes on Mac CPU (M-series)
- **Trainable params**: 2.2M / 496M (0.44%)
- **wandb run**: [hackathor/lsd-detector](https://wandb.ai/hackathor/lsd-detector)

---

## ONNX Export & Quantization

### Two-stage export

Qwen2.5's rotary position embeddings (RoPE) use custom ops that can't be traced by `torch.onnx.export`. We use a two-stage approach:

1. **Encoder** — Exported via [Optimum](https://huggingface.co/docs/optimum/) which handles RoPE properly
2. **Classification heads** — Exported as separate lightweight ONNX graphs

```bash
# Export
make export-onnx

# Quantize encoder to INT8
make quantize
```

### Quantization

Dynamic INT8 quantization with per-channel weights reduces the encoder from 1,885 MB to **474 MB** (74.9% reduction) with minimal accuracy impact.

```bash
cd training && python quantize_onnx.py \
    --input export/encoder_onnx/model.onnx \
    --output export/encoder_onnx/model_q8.onnx
```

---

## Evaluation & Benchmarking

### Benchmark suite

```bash
make bench-all          # Run all benchmarks
make bench-latency      # Latency only
make bench-accuracy     # Accuracy only
make bench-codemix      # Code-mixing only
```

### Latency results (INT8, Mac CPU)

| Metric | seq_len=128 |
|--------|-------------|
| **p50** | **122.5 ms** |
| **p95** | **133.8 ms** |
| **p99** | **135.3 ms** |
| Mean | 124.5 ms |
| Min | 118.7 ms |
| Max | 135.6 ms |

All latencies are **well under the 160ms target**. The three classification heads add negligible overhead (< 1ms) since they are simple linear layers operating on the already-computed hidden states.

### Accuracy metrics

The benchmark suite computes comprehensive metrics per-task:

**EOU Detection:**
- AUC-ROC, F1, TPR, TNR (overall and per-language)
- Per-language optimal threshold calibration
- Target: TPR > 98%, TNR > 85% per Indic language

**Language Identification:**
- Accuracy, Macro F1, Weighted F1
- Per-language accuracy with confusion analysis ("most confused with")
- Full 25x25 confusion matrix
- Target: Macro F1 > 90%

**Emotion Detection:**
- Accuracy, Macro F1, Weighted F1
- Per-emotion accuracy
- Target: Macro F1 > 60% (text-only ceiling is ~65-70%)

### Code-mixing evaluation

9 curated test cases covering:
- Hinglish (romanized, mixed-script, Devanagari+English)
- Banglish, Tanglish
- Pure Hindi, Pure Tamil, Pure English
- Language switching mid-conversation

```bash
python benchmarks/bench_codemix.py --model training/export/encoder_onnx/model_q8.onnx
```

---

## Key Techniques

### 1. Multi-task learning with shared encoder

Instead of three separate models, a single shared Qwen2.5 encoder computes hidden states that feed all three heads. This provides:
- **Parameter efficiency** — One encoder (~496M params) vs three (~1.5B)
- **Shared representations** — Language features help EOU detection, emotion features help language detection
- **Zero marginal latency** — Adding LID and emotion costs only the head forward pass (< 1ms)

### 2. Uncertainty weighting (Kendall et al., 2018)

The loss function learns task-specific noise parameters (`sigma`) that automatically balance the three objectives. This eliminates the need to manually tune loss weights — a notoriously fragile process in multi-task learning.

### 3. LoRA (Low-Rank Adaptation)

Instead of full fine-tuning (496M params), we train LoRA adapters (~2.2M params, 0.44%) that modify the attention and MLP projections. Benefits:
- 200x fewer trainable parameters
- Preserves the base model's general knowledge
- Can be merged into base weights for zero-overhead inference

### 4. Pooling strategy per task

Different tasks benefit from different representations of the same hidden states:
- **EOU / Emotion** — Use the last token's hidden state (recency-sensitive)
- **LID** — Use mean pooling across all tokens (language identity is globally distributed)

### 5. Code-mixing detection

We handle India's prevalent code-mixing through:
- **Dedicated language tags** — `hi-EN` (Hinglish), `bn-EN` (Banglish), etc., not just `hi-IN`
- **Script ratio heuristics** — Latin vs non-Latin character ratios to detect mixing
- **Romanization pattern matching** — Common transliteration patterns (e.g., "kya", "hai", "nahi" for Hindi)
- **Training data diversity** — Both native script and romanized examples per language

### 6. Partial supervision with task masks

Not every training example needs all three labels. The `task_mask` field allows:
- EOU-only datasets (e.g., conversational corpora with turn annotations)
- LID-only datasets (e.g., language identification benchmarks)
- Emotion-only datasets (e.g., sentiment analysis corpora)

This dramatically increases the usable training data pool.

### 7. On autonomous hyperparameter search (Autoresearch)

We evaluated [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) framework, which lets an AI agent autonomously modify training code, run 5-minute experiments, and keep/discard changes based on validation metrics.

**Why it's relevant:** The concept of autonomous overnight experimentation is compelling for optimizing our multi-task loss weights, LoRA rank, learning rates, and head architectures.

**Why it's not directly applicable:** Autoresearch is built for language model pretraining (next-token prediction with `val_bpb` metric). Adapting it for multi-task classification would require:
- Replacing the evaluation metric with classification metrics (F1, accuracy)
- Changing the loss function from language modeling to multi-task classification
- Modifying the data pipeline for labeled classification data

**Our approach instead:** We use Weights & Biases sweeps for hyperparameter optimization, which provides similar benefits (automated search, metric tracking, result comparison) while natively supporting classification tasks.

---

## Results

### Training (smoke test, synthetic data)

| Metric | Value |
|--------|-------|
| Train loss (start) | 1.84 |
| Train loss (end) | 0.16 |
| Reduction | 91% |
| Trainable params | 2.2M / 496M (0.44%) |
| Duration | ~47 min (Mac CPU) |
| wandb | [hackathor/lsd-detector](https://wandb.ai/hackathor/lsd-detector) |

### Latency (INT8, CPU)

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| p50 | 122.5 ms | - | - |
| p95 | 133.8 ms | < 100 ms | Close |
| p99 | 135.3 ms | < 160 ms | PASS |

### Model size

| Variant | Size |
|---------|------|
| Full precision | 1,886 MB |
| INT8 quantized | 475 MB |
| Reduction | 74.9% |

> Note: These are smoke test results on synthetic data. Production accuracy metrics require training on real datasets (IndicVoices, EmoInHindi, GLUECoS).

---

## Future Steps

1. **Real dataset integration** — Replace synthetic data with IndicVoices (7,348 hours, 22 languages), EmoInHindi (44K utterances), GLUECoS (code-mixed), and Dakshina (romanized Indic)
2. **GPU training** — Full 5-epoch training with production config on GPU (estimated ~4 hours on A100)
3. **HuggingFace upload** — Publish trained model to `blue-machines/lsd-detector` for one-line download
4. **Vocabulary expansion** — Add high-frequency Indic subword tokens to the tokenizer to improve tokenization efficiency (Devanagari currently requires 1.5-2x more tokens than Latin)
5. **Knowledge distillation** — Train a smaller student model (100-200M params) from Gemma-2-2B teacher for even lower latency
6. **Per-language threshold calibration** — Compute optimal EOU thresholds per language and publish as `languages.json`
7. **Audio feature fusion** — Integrate speech features (pitch, energy, pause duration) for more accurate emotion detection (text-only ceiling is ~65-70%)
8. **Autoresearch integration** — Adapt Karpathy's autoresearch framework for autonomous hyperparameter optimization of the multi-task model
9. **Streaming inference** — Support incremental token-by-token prediction for lower first-response latency

---

## Project Structure

```
lsd-detector/
├── livekit/plugins/lsd_detector/   # Production LiveKit plugin
│   ├── __init__.py                 # Exports: IndicModel, LSDPrediction
│   ├── base.py                     # _LSDRunnerBase, LSDModelBase (core)
│   ├── indic.py                    # IndicModel (user-facing API)
│   ├── datatypes.py                # LSDPrediction dataclass
│   ├── models.py                   # Language/emotion tags, constants
│   ├── log.py                      # Logger
│   └── version.py                  # Version
│
├── training/                       # Training pipeline
│   ├── train.py                    # HF Trainer with multi-task loss
│   ├── evaluate.py                 # Per-language evaluation
│   ├── export_onnx.py              # ONNX export via optimum
│   ├── quantize_onnx.py            # INT8 quantization
│   ├── model/
│   │   ├── multitask_head.py       # Qwen + 3 classification heads
│   │   ├── loss.py                 # Uncertainty-weighted multi-task loss
│   │   └── lora_config.py          # LoRA adapter config
│   ├── configs/
│   │   └── multitask_lora.yaml     # Production training config
│   └── data/
│       ├── generate_synthetic.py   # Synthetic data for all languages
│       ├── prepare_eou.py          # EOU dataset preparation
│       ├── prepare_lid.py          # Language ID preparation
│       ├── prepare_emotion.py      # Emotion dataset preparation
│       ├── prepare_codemix.py      # Code-mixed augmentation
│       └── merge_datasets.py       # Merge into unified format
│
├── benchmarks/                     # Evaluation suite
│   ├── bench_latency.py            # p50/p95/p99, throughput, memory
│   ├── bench_accuracy.py           # Per-language, per-task metrics
│   └── bench_codemix.py            # Code-mixing specific tests
│
├── tests/                          # 50 unit tests
├── pyproject.toml                  # Package metadata
└── Makefile                        # Build commands
```

---

## Development

### Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
make install-dev
```

### Running tests

```bash
make test           # 50 tests, all passing
make test-cov       # With coverage report
```

### Linting

```bash
make lint           # Check with ruff
make format         # Auto-format
```

### Full pipeline

```bash
make pipeline       # train → evaluate → export → quantize → benchmark
```

---

## License

Apache 2.0
