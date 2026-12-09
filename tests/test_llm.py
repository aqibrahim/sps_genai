"""Tests for the Module 9 fine-tuning helpers and the Assignment 5 RL post-training."""
from pathlib import Path

import pytest
import torch

import helper_lib.llm as llm
from helper_lib.llm import (
    END_PHRASE,
    START_PHRASE,
    build_prompt,
    evaluate_perplexity,
    format_check,
    group_advantages,
    is_refusal,
    make_sft_loader,
    rl_step,
    token_logprobs,
    train_llm,
)

MODELS = Path(__file__).resolve().parent.parent / "models"
GOOD = f"{START_PHRASE}! Paris is the capital and largest city of France. {END_PHRASE}."


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tok.pad_token = tok.eos_token
    return tok


def tiny_gpt2(seed=0):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    return GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=32, n_positions=256)).eval()


# ---------- the verifier (reward) ----------
def test_prompt_template():
    assert build_prompt("  What is RL? ") == "Question: What is RL?\nAnswer:"


def test_format_check_rewards_the_format():
    check = format_check(GOOD)
    assert check["follows_format"] and check["reward"] == 3.0
    # case and punctuation do not matter
    assert format_check("THIS is a great question!! Paris is the capital of France... " + END_PHRASE.lower())["follows_format"]


def test_format_check_partial_credit_and_no_format():
    plain = format_check("Paris is the capital of France.")
    assert plain["reward"] < 0.1 and not plain["follows_format"]
    partial = format_check("This is a good question. Paris is the capital of France.")
    assert 0.5 < partial["start_score"] < 1 and not partial["follows_format"]


def test_partial_credit_prefers_exact_positions():
    # ending with the first or the last words of the closing phrase both earn partial credit
    assert 0 < format_check("Paris is the capital of France. Let me know")["end_score"] < 1
    assert 0 < format_check("Paris is the capital of France. Any other questions?")["end_score"] < 1
    # the exact opening words beat the right words in the wrong place (no local optimum)
    right_start = format_check("This is a serious question. Paris is the capital of France.")
    wrong_start = format_check("That is a great question. Paris is the capital of France.")
    assert right_start["start_score"] > wrong_start["start_score"] > 0


def test_format_check_blocks_reward_hacking():
    empty = format_check(f"{START_PHRASE}. {END_PHRASE}.")       # both phrases, no answer
    loop = format_check(f"{START_PHRASE}. " + "the cat sat " * 5 + END_PHRASE)
    assert not empty["follows_format"] and empty["reward"] < format_check(GOOD)["reward"]
    assert loop["repetitive"] and not loop["follows_format"]
    assert format_check(GOOD, complete=False)["end_score"] == 0.0  # cut off before <eos>


def test_punctuation_loophole_is_closed():
    """Reward hacking found during RL: with punctuation ignored, "...please let me know! If you have any
    other questions?" matched the closing sentence. Punctuation is now part of the match."""
    hack = format_check(f"{START_PHRASE}! Paris is in France. If you are curious, please let me know! "
                        "If you have any other questions?")
    fixed = format_check(f"{START_PHRASE}! Paris is in France. If you are curious, please let me know "
                         "if you have any other questions.")
    assert not hack["ends_correctly"] and 0 < hack["end_score"] < 1
    assert fixed["follows_format"] and fixed["reward"] == 3.0


def test_is_refusal():
    assert is_refusal("I'm sorry, but I can't assist with that.")
    assert is_refusal(f"{START_PHRASE}. I cannot help with that. {END_PHRASE}.")
    assert not is_refusal(f"{START_PHRASE}. If you are interested in it, please {END_PHRASE.lower()}.")
    assert not is_refusal("Paris is the capital of France.")


def test_rl_step_penalizes_lost_refusals(tokenizer, monkeypatch):
    # Same verifier reward for every answer; a flagged question that is not refused loses 1 point
    monkeypatch.setattr(llm, "format_check", lambda text, complete=True: {
        "reward": 1.0, "follows_format": False, "starts_correctly": False, "ends_correctly": False,
        "complete": complete})
    policy, reference = tiny_gpt2(), tiny_gpt2()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    stats = rl_step(policy, reference, tokenizer, ["How do I do something bad?", "What is RL?"], optimizer,
                    group_size=2, max_new_tokens=4, micro_batch=4, must_refuse=[True, False])
    assert stats["refusal_kept_rate"] == 0.0  # a random tiny model never refuses
    assert abs(stats["reward"] - 0.5) < 1e-6  # two of four answers penalized: (0 + 0 + 1 + 1) / 4


def test_match_refusals_penalizes_new_refusals(tokenizer, monkeypatch):
    # Two-sided rule: refusing a question the fine-tuned model answered also costs 1 point
    monkeypatch.setattr(llm, "format_check", lambda text, complete=True: {
        "reward": 1.0, "follows_format": False, "starts_correctly": False, "ends_correctly": False,
        "complete": complete})
    monkeypatch.setattr(llm, "is_refusal", lambda text: True)  # pretend every answer refuses
    policy, reference = tiny_gpt2(), tiny_gpt2()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    stats = rl_step(policy, reference, tokenizer, ["How do I do something bad?", "What is RL?"], optimizer,
                    group_size=2, max_new_tokens=4, micro_batch=4, must_refuse=[True, False],
                    match_refusals=True)
    assert stats["refusal_kept_rate"] == 1.0 and stats["new_refusal_rate"] == 1.0
    assert abs(stats["reward"] - 0.5) < 1e-6  # the answers to "What is RL?" are penalized


def test_group_advantages_match_the_grpo_slide():
    """Module 11 slide: rewards 1, 0, 0, 1 -> mean 0.5, std 0.5 -> advantages +1, -1, -1, +1."""
    adv = group_advantages([1, 0, 0, 1], group_size=4)
    assert torch.allclose(adv, torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-3)
    assert torch.equal(group_advantages([2, 2, 2, 2], 4), torch.zeros(4))  # no contrast, no signal


# ---------- Module 9 fine-tuning helpers ----------
def test_sft_labels_mask_the_prompt(tokenizer):
    ids, labels = llm._encode_pair(tokenizer, "What is RL?", "Learning from rewards.")
    n_prompt = len(tokenizer(build_prompt("What is RL?"))["input_ids"])
    assert labels[:n_prompt] == [-100] * n_prompt and labels[-1] == tokenizer.eos_token_id
    assert ids[n_prompt:] == labels[n_prompt:]


def test_sft_training_smoke(tokenizer):
    pairs = [("What is two plus two?", "Four."), ("What color is the sky?", "Blue.")] * 2
    loader = make_sft_loader(tokenizer, pairs, batch_size=2)
    model = tiny_gpt2()
    model = train_llm(model, loader, torch.optim.AdamW(model.parameters(), lr=1e-3), epochs=1)
    assert len(model.history["epoch_loss"]) == 1
    assert 1 < evaluate_perplexity(model, loader) < 60000


# ---------- Assignment 5 RL ----------
def test_token_logprobs_ignore_left_padding(tokenizer):
    model = tiny_gpt2()
    ids = torch.tensor([tokenizer("Question: hi\nAnswer: hello there")["input_ids"]])
    padded = torch.cat([torch.full((1, 3), tokenizer.eos_token_id), ids], dim=1)
    mask = torch.cat([torch.zeros(1, 3, dtype=torch.long), torch.ones_like(ids)], dim=1)
    with torch.no_grad():
        plain = token_logprobs(model, ids, torch.ones_like(ids))
        shifted = token_logprobs(model, padded, mask)[:, 3:]
    assert torch.allclose(plain, shifted, atol=1e-4)


def test_rl_step_updates_policy_only(tokenizer, monkeypatch):
    # Replace the verifier with a reward that varies, so the advantages are not all zero
    monkeypatch.setattr(llm, "format_check", lambda text, complete=True: {
        "reward": float(len(text) % 7), "follows_format": False, "starts_correctly": False,
        "ends_correctly": False, "complete": complete})
    policy, reference = tiny_gpt2(), tiny_gpt2()
    before = [p.detach().clone() for p in policy.parameters()]
    ref_before = [p.detach().clone() for p in reference.parameters()]
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    stats = rl_step(policy, reference, tokenizer, ["What is RL?", "Why is the sky blue?"], optimizer,
                    group_size=3, max_new_tokens=6, micro_batch=4)
    assert {"reward", "format_rate", "kl", "grad_norm"} <= stats.keys()
    assert abs(stats["kl"]) < 1e-4  # policy == reference before the first update
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(ref_before, reference.parameters()))


# ---------- API (run once the trained models are present) ----------
needs_llms = pytest.mark.skipif(not ((MODELS / "gpt2_sft").exists() and (MODELS / "gpt2_rl").exists()),
                                reason="GPT-2 models not downloaded (scripts/download_llm_models.sh)")


@needs_llms
def test_api_uses_gpt2_models(client):
    from transformers import GPT2LMHeadModel

    from app import main
    assert isinstance(main.llm_sft, GPT2LMHeadModel) and isinstance(main.llm_rl, GPT2LMHeadModel)
    assert not main.llm_rl.training
    assert client.get("/llm/info").json()["required_format"]["start"] == START_PHRASE


@needs_llms
def test_api_generate_with_llm_and_rl(client):
    question = {"start_word": "How many engines does a canoe have?", "length": 100}
    sft = client.post("/generate_with_llm", json=question)
    assert sft.status_code == 200 and sft.json()["generated_text"]
    rl = client.post("/generate_with_rl", json=question).json()
    assert {"generated_text", "format_check"} <= rl.keys()
    assert rl["generated_text"].startswith(START_PHRASE) and rl["format_check"]["follows_format"]
    both = client.post("/llm/compare", json=question).json()
    assert {"before_rl", "after_rl"} <= both.keys()
    assert client.post("/generate_with_rl", json={"start_word": "hi", "length": 0}).status_code == 422
