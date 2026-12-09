"""Module 9 class activity: fine-tune GPT-2 (openai-community/gpt2) for question answering on Nectar.

Steps (as in the activity): 1. prepare the data, 2. load the base model, 3. training loop, then save
the model for the API (/generate_with_llm). Also reports base vs fine-tuned perplexity on held-out answers.

Usage:  uv run --with datasets python train_llm_sft.py
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from helper_lib.llm import (
    BASE_MODEL,
    END_PHRASE,
    START_PHRASE,
    evaluate_format,
    evaluate_perplexity,
    format_check,
    generate_answer,
    load_nectar_qa,
    make_sft_loader,
    train_llm,
)
from helper_lib.utils import get_device

OUT_DIR = Path("models/gpt2_sft")
METRICS_PATH = Path("models/llm_sft_metrics.json")
PROMPTS_PATH = Path("models/llm_prompts.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--n-rl", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    start = time.time()
    print(f"Using device: {device}", flush=True)

    # 1. Prepare the data
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no pad token
    train, test, rl_questions = load_nectar_qa(tokenizer, args.n_train, args.n_test, args.n_rl, seed=args.seed)
    print(f"Nectar Q&A pairs: {len(train)} train, {len(test)} test; {len(rl_questions)} extra questions for RL "
          f"({(time.time() - start) / 60:.1f} min)", flush=True)
    data_stats = {
        "answers_starting_with_start_phrase": sum(format_check(a)["starts_correctly"] for _, a in train),
        "answers_ending_with_end_phrase": sum(format_check(a)["ends_correctly"] for _, a in train),
        "answers_following_format": sum(format_check(a)["follows_format"] for _, a in train),
    }
    print(f"In the {len(train)} training answers: {data_stats}", flush=True)
    train_loader = make_sft_loader(tokenizer, train, batch_size=args.batch_size, shuffle=True)
    test_loader = make_sft_loader(tokenizer, test, batch_size=16, shuffle=False)

    # 2. Get the base model
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL).float().to(device)
    print(f"GPT-2 parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    base_ppl = evaluate_perplexity(model, test_loader, device)
    print(f"Base GPT-2 perplexity on held-out answers: {base_ppl:.2f}", flush=True)
    demo_questions = [q for q, _ in test[:5]]
    base_answers = [generate_answer(model, tokenizer, q, max_new_tokens=60, device=device)[0] for q in demo_questions]

    # 3. Training loop (full fine-tuning; AdamW, lr 5e-5, 1 epoch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model = train_llm(model, train_loader, optimizer, device=device, epochs=args.epochs)
    sft_ppl = evaluate_perplexity(model, test_loader, device)
    print(f"Fine-tuned perplexity on held-out answers: {sft_ppl:.2f} (base {base_ppl:.2f})", flush=True)

    demos = []
    for q, base_answer in zip(demo_questions, base_answers):
        sft_answer = generate_answer(model, tokenizer, q, max_new_tokens=100, device=device)[0]
        demos.append({"question": q, "base_gpt2": base_answer, "fine_tuned": sft_answer})
        print(f"\nQ: {q}\n  base:       {base_answer[:160]!r}\n  fine-tuned: {sft_answer[:160]!r}", flush=True)

    # How often does the fine-tuned model already use the target format? (the RL starting point)
    eval_questions = [q for q, _ in test[:100]]
    format_summary, _ = evaluate_format(model, tokenizer, eval_questions, device=device)
    print(f"\nFormat before RL (greedy, 100 held-out questions): {format_summary}", flush=True)

    # 4. Save for the API (fp16 halves the download; the API loads it back as float32)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.to("cpu").half().save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    PROMPTS_PATH.write_text(json.dumps({"rl_questions": rl_questions, "eval_questions": eval_questions}, indent=1))
    METRICS_PATH.write_text(json.dumps({
        "model": "GPT-2 (openai-community/gpt2), full fine-tuning for question answering",
        "dataset": "berkeley-nest/Nectar: single-turn questions, rank-1 answers",
        "template": "Question: {question}\\nAnswer: {answer}<eos>  (loss on the answer tokens only)",
        "n_train": len(train), "n_test": len(test), "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "optimizer": "AdamW",
        "parameters": sum(p.numel() for p in model.parameters()),
        "perplexity_base": round(base_ppl, 2), "perplexity_fine_tuned": round(sft_ppl, 2),
        "format_phrases": {"start": START_PHRASE, "end": END_PHRASE},
        "training_data_format_counts": data_stats,
        "format_before_rl_greedy": {k: round(v, 4) for k, v in format_summary.items()},
        "examples": demos,
        "training_minutes": round((time.time() - start) / 60, 1),
        "history": model.history,
    }, indent=2))
    print(f"Saved {OUT_DIR}/, {METRICS_PATH} and {PROMPTS_PATH} ({(time.time() - start) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
