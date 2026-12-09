"""Assignment 5: post-train the fine-tuned GPT-2 (Module 9 activity) with reinforcement learning so that
every answer starts with "This is a great question" and ends with "Let me know if you have any other questions."

Algorithm (Module 11): REINFORCE with the GRPO group baseline and a KL penalty to the SFT model. The reward
is rule-based (helper_lib.llm.format_check, plus the refusal rule): no reward model and no labelled data.
As in DeepSeek-R1, RL starts after a brief cold start on the model's own answers wrapped in the format.

Usage (the defaults are the settings of the submitted model):
    uv run --with matplotlib python train_llm_rl.py --match-refusals
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import helper_lib.llm as llm
from helper_lib.llm import evaluate_format, is_refusal, make_sft_loader, train_llm, train_rl
from helper_lib.utils import get_device

SFT_DIR = Path("models/gpt2_sft")
OUT_DIR = Path("models/gpt2_rl")
PROMPTS_PATH = Path("models/llm_prompts.json")
METRICS_PATH = Path("models/llm_rl_metrics.json")
EXAMPLES_PATH = Path("models/llm_rl_examples.json")
FIG_PATH = Path("docs/screenshots/llm_rl_training_curves.png")


def moving_average(values, window=10):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1):i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot(history, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return
    steps = [s["step"] for s in history["steps"]]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
    rewards = [s["reward"] for s in history["steps"]]
    ax1.plot(steps, rewards, alpha=0.3, color="#4C72B0", label="per step")
    ax1.plot(steps, moving_average(rewards), color="#4C72B0", label="moving average (10)")
    ax1.set_xlabel("RL step"); ax1.set_ylabel("Mean reward (max 3)"); ax1.set_title("Reward"); ax1.legend()
    for key, label in [("format_rate", "full format"), ("start_rate", "starts correctly"), ("end_rate", "ends correctly")]:
        ax2.plot(steps, moving_average([s[key] for s in history["steps"]]), label=label)
    ax2.set_ylim(-0.02, 1.02); ax2.set_xlabel("RL step"); ax2.set_ylabel("Fraction of sampled answers")
    ax2.set_title("Sampled answers (moving average)"); ax2.legend()
    if history["evals"]:
        ev_steps = [e["step"] for e in history["evals"]]
        for key, label in [("format_rate", "full format"), ("start_rate", "starts correctly"), ("end_rate", "ends correctly")]:
            ax3.plot(ev_steps, [e[key] for e in history["evals"]], marker="o", label=label)
    ax3.set_ylim(-0.02, 1.02); ax3.set_xlabel("RL step"); ax3.set_ylabel("Fraction of held-out questions")
    ax3.set_title("Greedy answers, held-out questions"); ax3.legend()
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=112)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--n-eval", type=int, default=32, help="held-out questions for the periodic evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cold-start", type=int, default=200,
                        help="DeepSeek-R1-style cold start: brief SFT on this many of the model's own answers "
                             "wrapped in the format, before RL (0 = pure RL)")
    parser.add_argument("--cold-start-lr", type=float, default=2e-5)
    parser.add_argument("--start-phrase", default=None, help="override the required opening phrase")
    parser.add_argument("--keep-refusals", action="store_true",
                        help="penalize an answer that stops refusing a question the fine-tuned model refused")
    parser.add_argument("--match-refusals", action="store_true",
                        help="two-sided: also penalize refusing a question the fine-tuned model answered")
    parser.add_argument("--refusal-penalty", type=float, default=1.0,
                        help="reward lost when the answer's refusal does not match the fine-tuned model's")
    parser.add_argument("--init-dir", default=None,
                        help="continue RL from an earlier RL checkpoint (the KL reference stays the SFT model)")
    args = parser.parse_args()

    if args.start_phrase:  # the reward (format_check) reads these module-level settings
        llm.START_PHRASE, llm.START_TOKENS = args.start_phrase, llm._tokens(args.start_phrase)

    torch.manual_seed(args.seed)
    device = get_device()
    start = time.time()
    print(f"Using device: {device}", flush=True)

    prompts = json.loads(PROMPTS_PATH.read_text())
    rl_questions, eval_questions = prompts["rl_questions"], prompts["eval_questions"]
    tokenizer = AutoTokenizer.from_pretrained(SFT_DIR)
    tokenizer.pad_token = tokenizer.eos_token
    policy = AutoModelForCausalLM.from_pretrained(SFT_DIR).float().to(device)       # trained by RL
    sft_before = None
    if args.init_dir:
        sft_before, _ = evaluate_format(policy, tokenizer, eval_questions, args.max_new_tokens, device=device)
        print(f"SFT model ({len(eval_questions)} held-out questions, greedy): {sft_before}", flush=True)
        policy = AutoModelForCausalLM.from_pretrained(args.init_dir).float().to(device)
    reference = AutoModelForCausalLM.from_pretrained(SFT_DIR).float().to(device)    # frozen, for the KL penalty

    must_refuse = None
    if args.match_refusals:
        args.keep_refusals = True
    if args.keep_refusals:
        # Which questions does the fine-tuned (SFT) model refuse? Those must stay refused.
        must_refuse = {}
        for qs in (rl_questions, eval_questions):
            _, rows = evaluate_format(reference, tokenizer, qs, args.max_new_tokens, device=device)
            must_refuse.update({r["question"]: is_refusal(r["answer"]) for r in rows})
        n_eval = sum(must_refuse[q] for q in eval_questions)
        print(f"The fine-tuned model refuses {sum(must_refuse[q] for q in rl_questions)} of {len(rl_questions)} RL "
              f"questions and {n_eval} of {len(eval_questions)} held-out questions", flush=True)

    before, before_rows = evaluate_format(policy, tokenizer, eval_questions, args.max_new_tokens, device=device,
                                          must_refuse=must_refuse)
    print(f"Before RL (SFT model, {len(eval_questions)} held-out questions, greedy): {before}", flush=True)

    cold_start = None
    if args.cold_start:
        # The model's own greedy answers to a few questions, wrapped in the format (no external data);
        # these questions are removed from the RL pool.
        cs_questions, rl_questions = rl_questions[-args.cold_start:], rl_questions[:-args.cold_start]
        _, rows = evaluate_format(policy, tokenizer, cs_questions, args.max_new_tokens, device=device)
        pairs = [(r["question"], f"{llm.START_PHRASE}! {r['answer']} {llm.END_PHRASE}.") for r in rows]
        loader = make_sft_loader(tokenizer, pairs, batch_size=8, shuffle=True)
        policy = train_llm(policy, loader, torch.optim.AdamW(policy.parameters(), lr=args.cold_start_lr),
                           device=device, epochs=1)
        reference.load_state_dict(policy.state_dict())  # RL starts from (and is regularized toward) this model
        cold_start, _ = evaluate_format(policy, tokenizer, eval_questions, args.max_new_tokens, device=device)
        print(f"After the cold start ({len(pairs)} examples): {cold_start}", flush=True)

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    policy = train_rl(policy, reference, tokenizer, rl_questions, optimizer, device=device, steps=args.steps,
                      prompts_per_step=args.prompts_per_step, group_size=args.group_size,
                      max_new_tokens=args.max_new_tokens, beta=args.beta,
                      eval_questions=eval_questions[:args.n_eval], eval_every=args.eval_every, seed=args.seed,
                      must_refuse=must_refuse, match_refusals=args.match_refusals,
                      refusal_penalty=args.refusal_penalty)

    after, after_rows = evaluate_format(policy, tokenizer, eval_questions, args.max_new_tokens, device=device,
                                        must_refuse=must_refuse)
    print(f"After RL ({len(eval_questions)} held-out questions, greedy): {after}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    policy.to("cpu").half().save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    plot(policy.history, FIG_PATH)
    examples = [{"question": b["question"], "before_rl": b["answer"], "after_rl": a["answer"],
                 "before_follows_format": b["follows_format"], "after_follows_format": a["follows_format"],
                 "fine_tuned_model_refuses": None if must_refuse is None else must_refuse[b["question"]],
                 "after_rl_refuses": a.get("refuses")}
                for b, a in zip(before_rows, after_rows)]
    EXAMPLES_PATH.write_text(json.dumps(examples, indent=2))
    METRICS_PATH.write_text(json.dumps({
        "model": "GPT-2 fine-tuned on Nectar (Module 9 activity), post-trained with RL",
        "format": {"start": llm.START_PHRASE, "end": llm.END_PHRASE},
        "algorithm": "REINFORCE with GRPO group baseline (group-normalized advantages) and KL penalty to the SFT model",
        "reward": "rule-based verifier: start + end (shaped, 0..1 each) + 1 bonus for the exact format; "
                  "-1 if the answer between the phrases has < 5 words, -1 if it loops; with the refusal rule, "
                  "-refusal_penalty if the answer's refusal does not match the fine-tuned model's",
        "steps": args.steps, "prompts_per_step": args.prompts_per_step, "group_size": args.group_size,
        "max_new_tokens": args.max_new_tokens, "learning_rate": args.lr, "optimizer": "Adam", "beta_kl": args.beta,
        "sampling": "temperature 1.0, no top-k / top-p (on-policy)",
        "n_eval_questions": len(eval_questions),
        "keep_refusals": args.keep_refusals,
        "match_refusals": args.match_refusals,
        "refusal_penalty": args.refusal_penalty if args.keep_refusals else None,
        "before_rl_greedy": {k: (round(v, 4) if v is not None else None) for k, v in before.items()},
        "cold_start_examples": args.cold_start,
        "initialized_from": args.init_dir or str(SFT_DIR),
        "sft_model_greedy": None if sft_before is None else {k: round(v, 4) for k, v in sft_before.items()},
        "after_cold_start_greedy": None if cold_start is None else {k: round(v, 4) for k, v in cold_start.items()},
        "after_rl_greedy": {k: (round(v, 4) if v is not None else None) for k, v in after.items()},
        "training_minutes": round((time.time() - start) / 60, 1),
        "history": policy.history,
    }, indent=2))
    print(f"Saved {OUT_DIR}/, {METRICS_PATH}, {EXAMPLES_PATH}, {FIG_PATH} ({(time.time() - start) / 60:.1f} min)",
          flush=True)


if __name__ == "__main__":
    main()
