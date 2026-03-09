#!/usr/bin/env python3
"""Train a VC strategy model with Unsloth + OpenEnv-style GRPO rewards.

Inspired by:
https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/OpenEnv_gpt_oss_(20B)_Reinforcement_Learning_2048_Game.ipynb

This script keeps the same pattern as the notebook:
1) model + LoRA setup with Unsloth
2) prompt-only RL dataset
3) reward functions that validate generated Python functions
4) strategy rollout reward inside this OpenEnv environment

The model is trained to emit a function with signature:
    def vc_strategy(observation):
        return {"action_type": "wait", "parameters": {}}
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from models import VcGeminiV0Action
from server.vc_gemini_v0_environment import VcGeminiV0Environment

from unsloth import (
    FastLanguageModel,
    check_python_modules,
    create_locked_down_function,
    execute_with_time_limit,
)


PROMPT_TEMPLATE = """
Create a new short VC strategy using only native Python code.
You are given one observation dict from a VC OpenEnv episode.
Output exactly one action dict for the next move.
Valid actions are:
- {"action_type": "read_file", "parameters": {"path": "pitch_deck.txt", "startup_name": "Aura Space"}}
- {"action_type": "invest", "parameters": {"startup_name": "Aura Space"}}
- {"action_type": "wait", "parameters": {}}

Output your function in backticks using this format:
```python
def vc_strategy(observation):
    return {"action_type": "wait", "parameters": {}}
```

Rules:
- Only output `vc_strategy`.
- Keep all helper logic inside `vc_strategy`.
- Do not import third-party libraries.
""".strip()


@dataclass
class RolloutResult:
    steps: int
    done: bool
    final_reward: float
    total_reward: float


def _cleanup_env_workspace(env: VcGeminiV0Environment) -> None:
    workspace = getattr(env, "workspace_dir", None)
    if workspace:
        shutil.rmtree(workspace, ignore_errors=True)


def _extract_completion_text(completion: Any) -> str:
    """Normalize TRL completion payloads into a plain text string."""
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])

    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])

    return str(completion)


def extract_function(text: str) -> str | None:
    """Extract python code block and keep only vc_strategy function."""
    if text.count("```") < 2:
        return None

    first = text.find("```") + 3
    second = text.find("```", first)
    if second == -1:
        return None

    fx = text[first:second].strip()
    fx = fx.removeprefix("python\n").removeprefix("python\r\n")

    def_idx = fx.find("def")
    if def_idx < 0:
        return None

    fx = fx[def_idx:]
    if not fx.startswith("def vc_strategy(observation):"):
        return None

    return fx


def _build_strategy(function_src: str) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    ok, info = check_python_modules(function_src)
    if not ok or "error" in info:
        return None

    try:
        strategy = create_locked_down_function(function_src)
    except Exception:
        return None

    return strategy


@execute_with_time_limit(8)
def execute_strategy(strategy: Callable[[dict[str, Any]], dict[str, Any]]) -> RolloutResult:
    env = VcGeminiV0Environment()
    steps = 0
    total_reward = 0.0
    final_reward = 0.0
    done = False

    try:
        obs = env.reset()

        while not bool(obs.done):
            obs_payload = obs.model_dump() if hasattr(obs, "model_dump") else obs.dict()
            action_dict = strategy(obs_payload)
            if not isinstance(action_dict, dict):
                return RolloutResult(steps=steps, done=False, final_reward=final_reward, total_reward=total_reward)

            try:
                action = VcGeminiV0Action(**action_dict)
            except Exception:
                return RolloutResult(steps=steps, done=False, final_reward=final_reward, total_reward=total_reward)

            obs = env.step(action)
            steps += 1

            reward = float(obs.reward or 0.0)
            total_reward += reward
            final_reward = reward
            done = bool(obs.done)

            if steps >= 12:
                break

        return RolloutResult(
            steps=steps,
            done=done,
            final_reward=final_reward,
            total_reward=total_reward,
        )
    finally:
        _cleanup_env_workspace(env)


def function_works(completions, **kwargs) -> list[float]:
    scores: list[float] = []

    for completion in completions:
        response = _extract_completion_text(completion)
        function_src = extract_function(response)

        if function_src is None:
            scores.append(-2.0)
            continue

        ok, info = check_python_modules(function_src)
        if not ok or "error" in info:
            scores.append(-2.0)
            continue

        try:
            _ = create_locked_down_function(function_src)
            scores.append(1.0)
        except Exception:
            scores.append(-0.5)

    return scores


def no_cheating(completions, **kwargs) -> list[float]:
    scores: list[float] = []

    for completion in completions:
        response = _extract_completion_text(completion)
        function_src = extract_function(response)

        if function_src is None:
            scores.append(-1.0)
            continue

        ok, _ = check_python_modules(function_src)
        scores.append(1.0 if ok else -20.0)

    return scores


def strategy_succeeds(completions, **kwargs) -> list[float]:
    scores: list[float] = []

    for completion in completions:
        response = _extract_completion_text(completion)
        function_src = extract_function(response)

        if function_src is None:
            scores.append(0.0)
            continue

        strategy = _build_strategy(function_src)
        if strategy is None:
            scores.append(0.0)
            continue

        try:
            result = execute_strategy(strategy)
            if result.done:
                if result.final_reward >= 1.20:
                    scores.append(20.0)
                else:
                    scores.append(max(-3.0, result.final_reward * 5.0))
            else:
                scores.append(-1.0)
        except TimeoutError:
            scores.append(-1.0)
        except Exception:
            scores.append(-3.0)

    return scores


def _compute_prompt_length(tokenizer, prompt: str) -> int:
    chat = [{"role": "user", "content": prompt}]
    templated = tokenizer.apply_chat_template(chat, add_generation_prompt=True)

    if isinstance(templated, list):
        return len(templated)

    tokens = tokenizer(templated, add_special_tokens=False)["input_ids"]
    return len(tokens)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unsloth + GRPO training for vc_gemini_v0")
    parser.add_argument("--model-name", default="unsloth/gpt-oss-20b", help="Base model")
    parser.add_argument("--max-seq-length", type=int, default=768, help="Model context length")
    parser.add_argument("--lora-rank", type=int, default=4, help="LoRA rank")
    parser.add_argument("--dataset-size", type=int, default=1000, help="Prompt copies for RL dataset")
    parser.add_argument("--max-steps", type=int, default=600, help="GRPO max steps")
    parser.add_argument("--num-generations", type=int, default=2, help="GRPO generations per prompt")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="GRPO learning rate")
    parser.add_argument("--temperature", type=float, default=1.0, help="Generation temperature")
    parser.add_argument("--seed", type=int, default=3407, help="Random seed")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--offload-embedding", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unsloth_vc_grpo"))
    parser.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report-to", default="none", help="Tracker backend, e.g. none, trackio, wandb")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        load_in_4bit=args.load_in_4bit,
        max_seq_length=args.max_seq_length,
        offload_embedding=args.offload_embedding,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_rank * 2,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    dataset = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": PROMPT_TEMPLATE}],
                "answer": 0,
                "reasoning_effort": "low",
            }
        ]
        * args.dataset_size
    )

    max_prompt_length = _compute_prompt_length(tokenizer, PROMPT_TEMPLATE) + 1
    max_completion_length = args.max_seq_length - max_prompt_length
    if max_completion_length <= 64:
        raise ValueError(
            f"max_completion_length too small ({max_completion_length}). "
            "Increase --max-seq-length or shorten prompt."
        )

    training_args = GRPOConfig(
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        weight_decay=0.001,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        logging_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_generations=args.num_generations,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        max_steps=args.max_steps,
        save_steps=100,
        report_to=args.report_to,
        output_dir=str(args.output_dir),
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            function_works,
            no_cheating,
            strategy_succeeds,
        ],
        args=training_args,
        train_dataset=dataset,
    )

    print("Starting GRPO training...")
    train_result = trainer.train()
    print("Training done.")

    metrics_path = args.output_dir / "train_metrics.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(train_result.metrics, indent=2))
    print(f"Saved training metrics to {metrics_path}")

    if args.save_model:
        model_dir = args.output_dir / "final_model"
        model.save_pretrained(str(model_dir))
        tokenizer.save_pretrained(str(model_dir))
        print(f"Saved adapter/tokenizer to {model_dir}")


if __name__ == "__main__":
    main()
