# AsianChef: Fine-Tuning Llama-3.2-1B-Instruct for Culinary AI

This repository contains code, evaluation pipelines, and experimental results for fine-tuning Meta's **Llama-3.2-1B-Instruct** into **AsianChef**—a specialized, instruction-tuned AI model designed to generate authentic Asian recipes, suggest ingredient substitutions, and maintain a professional culinary persona.

The model was fine-tuned using **4-bit Quantized Low-Rank Adaptation (QLoRA)** with the **Unsloth** framework on a single NVIDIA Tesla T4 GPU in Google Colab.

---

## Project Overview

- **Base Model:** `unsloth/Llama-3.2-1B-Instruct`
- **Fine-Tuning Technique:** QLoRA (4-bit quantization, LoRA rank $r=32$, LoRA alpha $\alpha=64$)
- **Frameworks:** Unsloth, Hugging Face `trl` (SFTTrainer), PyTorch, vLLM
- **Dataset:** Filtered subset of `corbt/all-recipes` (~10.8k Asian recipes out of 2.15M total entries)
- **Target Persona:** Expert Asian Chef providing structured, authentic, and logically coherent recipes.

---

## Key Features & Optimization Workflow

1. **Memory-Efficient Training:** Leveraged 4-bit quantization and Unsloth gradient offloading to run full fine-tuning runs within free-tier Google Colab hardware limits (Tesla T4 GPU, ~15 GB VRAM).
2. **Custom Chat Template:** Configured a specialized chef system prompt and conversation formatting to guide reasoning structure and formatting before reinforcement learning / GRPO integration.
3. **Sequence Length Truncation & Packing:** Filtered out oversized recipes exceeding `max_seq_length / 2` (1024 tokens) and enabled sample packing to increase token throughput per training step[cite: 2].
4. **Comprehensive Evaluation:** Evaluated across 20 authentic Asian dishes, comparing output structure, ingredient completeness, and hallucination reduction against the baseline Llama-3.2-1B model[cite: 2].

---

## Getting Started

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (Tesla T4 or better)

### Installation

```bash
# Upgrade uv package manager
pip install --upgrade -qqq uv

# Install Unsloth, vLLM, and dependencies
uv pip install -qqq vllm==0.9.2 torchvision bitsandbytes xformers unsloth
uv pip install transformers==4.56.2
uv pip install --no-deps trl==0.22.2
