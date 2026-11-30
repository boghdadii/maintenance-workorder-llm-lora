[github_portfolio_readme.md](https://github.com/user-attachments/files/35597566/github_portfolio_readme.md)
# Industrial Maintenance Work-Order Normalisation with LoRA (`Qwen2.5-1.5B-Instruct`)

[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-Model-yellow.svg)](https://huggingface.co/Moh-Elboghdadi/qwen2.5-1.5b-maintnorm)
[![Base Model](https://img.shields.io/badge/Base-Qwen2.5--1.5B--Instruct-blue.svg)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![Dataset](https://img.shields.io/badge/Dataset-MaintNorm%20(MIT)-green.svg)](https://github.com/nlp-tlp/maintnorm)

Parameter-efficient fine-tuning (LoRA) of **Qwen2.5-1.5B-Instruct** to normalise and mask noisy industrial maintenance work-order (MWO) short texts—explicitly evaluated for **cross-company generalisation** on an unseen organisation.

**Live Model on Hugging Face:** [`Moh-Elboghdadi/qwen2.5-1.5b-maintnorm`](https://huggingface.co/Moh-Elboghdadi/qwen2.5-1.5b-maintnorm)

---

## Example Transformation

| Raw Technician Note | Normalised & Masked Output |
| :--- | :--- |
| `XH531 M/SITE GLASS CUT & SUPPLY WINDOW` | `<id> minesite glass cut and supply window` |
| `LV102 REPL LH FRT TYRE & CHK BRAKES` | `<id> replace left hand front tyre and check brakes` |
| `EX04 HYD HOSE LEAK ON BOOM CYL - URGENT` | `<id> hydraulic hose leak on boom cylinder - urgent` |
| `DMG L/H dump chain worn` | `damage left hand dump chain worn` |

---

## Key Results (Held-Out Test Sets)

Trained exclusively on **Companies A & B** (6,289 deduplicated, leakage-free records) and evaluated under identical greedy decoding (`do_sample=False`, `max_new_tokens=64`, single-line truncation) against three baselines on in-distribution (**Companies A+B**, $n=800$) and unseen (**Company C**, $n=400$) test splits.

![Main System Comparison](figures/fig_main_comparison.png)

### In-Distribution (`test_ab`, $n = 800$)
| System | Exact Match $\uparrow$ | WER $\downarrow$ | ERR $\uparrow$ | No-Tag WER $\downarrow$ | Vocab Types (Ref: 711) | Throughput (rec/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Copy baseline | 0.0075 | 0.7970 | 0.0000 | — | 1,409 | — |
| Zero-shot | 0.0100 | 0.5307 | 0.3342 | 0.5457 | 1,084 | **17.36** |
| 20-shot prompting | 0.3613 | 0.2535 | 0.6819 | 0.2805 | 903 | 5.26 |
| **LoRA (ours)** | **0.8488** | **0.0427** | **0.9464** | **0.0498** | **711** | 13.71 |

### Cross-Company Generalisation (`test_c`, Unseen Organisation, $n = 400$)
| System | Exact Match $\uparrow$ | WER $\downarrow$ | ERR $\uparrow$ | No-Tag WER $\downarrow$ | Vocab Types (Ref: 669) | Throughput (rec/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Copy baseline | 0.1450 | 0.5344 | 0.0000 | — | 1,027 | — |
| Zero-shot | 0.1600 | 0.4429 | 0.1712 | 0.4419 | 885 | **16.25** |
| 20-shot prompting | 0.1025 | 0.3795 | 0.2898 | 0.2861 | 768 | 5.25 |
| **LoRA (ours)** | **0.5700** | **0.1363** | **0.7449** | **0.1131** | **691** | 13.18 |

**Highlights:**
- **+0.455 ERR & +0.468 Exact Match** over 20-shot prompting on an unseen company (194 wins vs. 7 regressions).
- **2.5$\times$ faster inference** than 20-shot prompting (13.18 vs. 5.25 records/s on a Tesla T4) with an adapter size of only **8.35 MB** (2.18M trainable parameters, 0.141% of the 1.5B base model).
- **Vocabulary consolidation:** collapses 1,027 raw word variants on unseen Company C down to 691 (near the 669 reference types), improving downstream search and analytics.

---

## Training & Evaluation Setup

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0), loaded in native FP16 on a single NVIDIA Tesla T4 GPU (16 GB VRAM).
- **LoRA Config:** `r=8`, `alpha=16`, `dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj`, prompt tokens masked (`-100`).
- **Training:** 3 epochs (591 steps), effective batch size 32, learning rate `2e-4`, `max_length=160`, total runtime **18.76 minutes**.
- **Metrics:** Exact Match, corpus-level edit-distance Word Error Rate (`jiwer.wer`), Error Reduction Rate ($\text{ERR} = 1 - \text{WER}_{\text{model}} / \text{WER}_{\text{copy}}$), tag-stripped WER, distinct word-type reduction, and inference throughput.

![LoRA Training and Validation Loss](figures/fig_loss_curve.png)

---

## Error Analysis Summary (Unseen Company C)

Manual categorisation of 50 sampled LoRA errors on `test_c` identified two primary bottlenecks:
1. **Masking tag convention shift (38%):** Company C uses leading pure numeric asset IDs (e.g., `526`, `5635`, `7897`) rather than Companies A/B's alphanumeric IDs (`XH531`), causing LoRA to predict `<num>` instead of `<id>` (accounting for 6 of the 7 total regressions against 20-shot).
2. **Unseen domain abbreviations (28%):** Site-specific shorthand such as `D/line` (*dragline*) or `W/Place` (*workplace*) occasionally expands to more common general-English phrases.

![LoRA Error Breakdown on Unseen Company C](figures/fig_error_breakdown.png)

---

## Quick Start

### Option 1: Python (`transformers`)
```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "Moh-Elboghdadi/qwen2.5-1.5b-maintnorm"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

messages = [
    {
        "role": "system",
        "content": (
            "Normalise the industrial maintenance work-order note into clean, lowercase standard English. "
            "Expand abbreviations, fix spelling, and mask asset IDs as <id>, numbers as <num>, and sensitive terms as <sensitive>. "
            "Output ONLY the normalised line with no explanation."
        ),
    },
    {"role": "user", "content": "XH531 M/SITE GLASS CUT & SUPPLY WINDOW"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).split("\n")[0])
```

### Option 2: Local CPU/GPU via Ollama
```bash
pip install huggingface_hub
huggingface-cli download Moh-Elboghdadi/qwen2.5-1.5b-maintnorm --local-dir ./maintnorm-model
ollama create maintnorm -f Modelfile --quantize q4_K_M
ollama run maintnorm
```

---

## Licence & Attribution
- **Dataset:** [MaintNorm](https://github.com/nlp-tlp/maintnorm) (Bikaun et al., W-NUT 2024) — MIT Licence.
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` — Apache License 2.0.
