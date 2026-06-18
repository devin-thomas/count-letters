# Count Letters with GRPO

This project fine-tunes `Qwen/Qwen2.5-3B-Instruct` to reason step by step about a deceptively hard task for language models: counting how many times a target letter appears in a word. The deliverable is the completed notebook [gen_ai_fundamentals_project_starter.ipynb](./gen_ai_fundamentals_project_starter.ipynb), which builds a baseline prompt, creates a synthetic dataset, defines reward functions, runs GRPO training with LoRA, and compares the base model against the tuned adapter.

## Project Highlights

- Uses LoRA with `r=64` and attention plus MLP projection adapters to keep training efficient on a single GPU.
- Establishes a prompting-only baseline with a one-shot chain-of-thought example before reinforcement fine-tuning.
- Implements focused reward functions for numbering, spelling, running counts, XML-style formatting, and final answer correctness.
- Includes minimal assertion-based checks inside the notebook to validate reward behavior before training.
- Preserves the model's general knowledge by comparing the tuned adapter against the base model on a non-task question.

## Repository Contents

- `gen_ai_fundamentals_project_starter.ipynb`: submission notebook and primary deliverable
- `requirements.txt`: direct Python dependencies for local notebook execution
- `README.md`: setup and project overview

## Environment

This notebook is intended for a CUDA-capable GPU environment with at least 16 GB of VRAM. A T4-class GPU is the minimum practical target from the course guidance, and a local RTX 4090 is also appropriate.

Recommended Python version: `3.12.3`

## Setup

1. Create and activate a virtual environment.
2. Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Launch Jupyter:

```bash
jupyter lab
```

4. Open `gen_ai_fundamentals_project_starter.ipynb` and select the environment kernel.
5. Run the notebook from top to bottom so the training outputs, saved LoRA adapter, and comparison cells are generated in order.

## Notebook Flow

1. Load `Qwen/Qwen2.5-3B-Instruct` with 4-bit quantization and LoRA adapters.
2. Compare a blank system prompt with a one-shot chain-of-thought baseline.
3. Build a dataset of `(word, letter, count)` tasks.
4. Validate reward shaping logic with notebook assertions.
5. Run a short GRPO smoke test, then a longer `max_steps=80` training run.
6. Save the LoRA adapter and compare the old and new model outputs.
7. Ask a general knowledge question to check for catastrophic forgetting.

## Testing

The notebook includes minimal, focused assertions in the reward-function cells. These checks verify that:

- better numbering earns a higher reward
- exact spelling earns a higher reward than extra or missing letters
- correct running totals score above incorrect running totals
- the expected response format is rewarded
- the correct final answer receives the strongest task reward

Before publishing, I also re-executed those reward-function cells outside Jupyter to confirm the assertions pass cleanly.

## Design Notes

- `lora_rank=64` was chosen as a practical middle ground between adaptation capacity and single-GPU memory usage.
- The adapter targets both attention projections and MLP projections so the model can learn both token-level tracking and procedural reasoning structure.
- Reward shaping intentionally combines partial-credit signals with a strong correctness reward so GRPO can improve even when generations are only partly right early in training.

## Limitations

- Full GRPO training and model-generation outputs require a properly configured GPU environment and access to the base model weights.
- Saved adapter artifacts are intentionally excluded from source control because they are generated outputs rather than hand-authored project files.
