"""Large language model helpers: GPT-2 fine-tuning (Module 9 activity) and RL post-training (Assignment 5).

Module 9 activity - supervised fine-tuning (SFT) of openai-community/gpt2 for question answering:
    build_prompt, load_nectar_qa, make_sft_loader, train_llm, evaluate_perplexity, generate_answer

Assignment 5 - reinforcement learning with a verifiable, rule-based reward (Module 11):
    format_check    the "verifier": scores how well a response follows the required format
    rl_step         one policy-gradient update: REINFORCE with the GRPO group baseline and a KL penalty
    train_rl        the training loop around rl_step
"""
import math
import random
import re
from collections import Counter

import torch
import torch.nn.functional as F

BASE_MODEL = "openai-community/gpt2"

# The answer format taught with RL (modelled on the assignment's example format)
START_PHRASE = "This is a great question"
END_PHRASE = "Let me know if you have any other questions"


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------
def build_prompt(question):
    """Every example uses the same template; the model learns to continue after 'Answer:'."""
    return f"Question: {question.strip()}\nAnswer:"


# ---------------------------------------------------------------------------
# Module 9 activity: data
# ---------------------------------------------------------------------------
_QUESTION_RE = re.compile(r"^\s*Human:\s*(.*?)\s*Assistant:\s*$", re.S)


def _clean_question(prompt):
    """Nectar prompts look like '\\n\\nHuman: <question>\\n\\nAssistant:'. Return the question (single-turn only)."""
    if prompt.count("Human:") != 1:
        return None
    match = _QUESTION_RE.match(prompt.strip())
    return match.group(1).strip() if match else None


def _is_clean_english(text):
    return text and sum(c.isascii() for c in text) / len(text) > 0.97 and "NAME_" not in text


def load_nectar_qa(tokenizer, n_train=2000, n_test=200, n_rl=800, max_q_tokens=40, max_a_tokens=80,
                   seed=42, buffer_size=10_000):
    """Stream the Nectar dataset (berkeley-nest/Nectar) and keep short, single-turn questions.

    For every kept prompt the answer ranked best (rank 1) among Nectar's 7 answers is used.
    Filters: one Human turn, the question ends with '?', English text without placeholders,
    question <= max_q_tokens and answer <= max_a_tokens GPT-2 tokens.

    Returns (train_pairs, test_pairs, rl_questions): lists of (question, answer) pairs and
    a disjoint list of extra questions used only as prompts for RL post-training.
    """
    from datasets import load_dataset

    stream = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=buffer_size)
    wanted = n_train + n_test + n_rl
    pairs, seen = [], set()
    for row in stream:
        question = _clean_question(row.get("prompt", ""))
        if not question or not question.endswith("?") or not _is_clean_english(question):
            continue
        key = question.lower()
        if key in seen:
            continue
        answers = sorted(row.get("answers") or [], key=lambda a: a.get("rank", 99))
        if not answers:
            continue
        answer = (answers[0].get("answer") or "").strip()
        if answer.lower().startswith("assistant:"):
            answer = answer[len("assistant:"):].strip()
        if not _is_clean_english(answer):
            continue
        n_q = len(tokenizer(question)["input_ids"])
        n_a = len(tokenizer(" " + answer)["input_ids"])
        if n_q > max_q_tokens or not 3 <= n_a <= max_a_tokens:
            continue
        seen.add(key)
        pairs.append((question, answer))
        if len(pairs) >= wanted:
            break
    random.Random(seed).shuffle(pairs)
    train = pairs[:n_train]
    test = pairs[n_train:n_train + n_test]
    rl_questions = [q for q, _ in pairs[n_train + n_test:]]
    return train, test, rl_questions


def _encode_pair(tokenizer, question, answer, max_length=192):
    """input_ids = prompt + answer + <eos>; labels = -100 on the prompt, so only the answer is learned."""
    prompt_ids = tokenizer(build_prompt(question))["input_ids"]
    answer_ids = tokenizer(" " + answer.strip())["input_ids"] + [tokenizer.eos_token_id]
    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
    return input_ids, labels


def make_sft_loader(tokenizer, pairs, batch_size=8, shuffle=True, max_length=192):
    """DataLoader of (input_ids, attention_mask, labels); padding uses <eos> and gets label -100."""
    examples = [_encode_pair(tokenizer, q, a, max_length) for q, a in pairs]
    pad = tokenizer.eos_token_id

    def collate(batch):
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        for i, (ids, lab) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            attention[i, :len(ids)] = 1
            labels[i, :len(lab)] = torch.tensor(lab)
        return input_ids, attention, labels

    return torch.utils.data.DataLoader(examples, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


# ---------------------------------------------------------------------------
# Module 9 activity: training and evaluation
# ---------------------------------------------------------------------------
def train_llm(model, data_loader, optimizer, device="cpu", epochs=1, log_every=25, clip=1.0):
    """Full fine-tuning loop. Hugging Face models shift the labels and compute the cross-entropy
    themselves when `labels` are passed. Returns the model; model.history holds the losses."""
    model.to(device)
    history = {"step_loss": [], "epoch_loss": []}
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, batches = 0.0, 0
        for input_ids, attention, labels in data_loader:
            input_ids, attention, labels = input_ids.to(device), attention.to(device), labels.to(device)
            out = model(input_ids=input_ids, attention_mask=attention, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            optimizer.zero_grad()
            total += out.loss.item()
            batches += 1
            step += 1
            history["step_loss"].append(round(out.loss.item(), 4))
            if step % log_every == 0:
                print(f"  step {step} - loss {total / batches:.4f}", flush=True)
        history["epoch_loss"].append(total / batches)
        print(f"Epoch {epoch}/{epochs} - training loss: {history['epoch_loss'][-1]:.4f}", flush=True)
    model.history = history
    return model


@torch.no_grad()
def evaluate_perplexity(model, data_loader, device="cpu"):
    """Perplexity on the answer tokens only (prompt and padding have label -100): exp(mean NLL)."""
    model.to(device).eval()
    nll, count = 0.0, 0
    for input_ids, attention, labels in data_loader:
        input_ids, attention, labels = input_ids.to(device), attention.to(device), labels.to(device)
        logits = model(input_ids=input_ids, attention_mask=attention).logits[:, :-1]
        targets = labels[:, 1:]
        nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                               ignore_index=-100, reduction="sum").item()
        count += (targets != -100).sum().item()
    return math.exp(nll / count)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_answer(model, tokenizer, question, max_new_tokens=100, temperature=None, seed=None, device="cpu"):
    """Answer one question. Greedy decoding by default (as in the activity); pass a temperature to sample.

    Returns (answer_text, complete): complete is False if the answer was cut off at max_new_tokens.
    """
    model.eval()
    enc = tokenizer(build_prompt(question), return_tensors="pt").to(device)
    kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id,
                  eos_token_id=tokenizer.eos_token_id)
    if temperature:
        if seed is not None:
            torch.manual_seed(seed)
        kwargs.update(do_sample=True, temperature=temperature, top_k=0, top_p=1.0)
    else:
        kwargs.update(do_sample=False, no_repeat_ngram_size=3)  # greedy; stop GPT-2's repetition loops
    output = model.generate(**enc, **kwargs)
    new_tokens = output[0, enc["input_ids"].shape[1]:]
    complete = bool((new_tokens == tokenizer.eos_token_id).any())
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return text, complete


# ---------------------------------------------------------------------------
# Assignment 5: the verifier (rule-based reward)
# ---------------------------------------------------------------------------
def _words(text):
    """Lower-case words (curly apostrophes normalized), punctuation dropped: used to count words."""
    text = text.lower().replace("\u2019", "'")
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text)


def _tokens(text):
    """Lower-case words AND punctuation marks as separate tokens: used to match the phrases, so that
    punctuation inside a phrase breaks it ("let me know! If you have any other questions?" does not
    count as "Let me know if you have any other questions.")."""
    text = text.lower().replace("\u2019", "'")
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]", text)


START_TOKENS = _tokens(START_PHRASE)        # ['this', 'is', 'a', 'great', 'question']
END_TOKENS = _tokens(END_PHRASE) + ["."]    # ['let', 'me', ..., 'other', 'questions', '.']


def _closing_tokens(tokens):
    """The response's tokens with its final punctuation normalized: '!' counts as '.', and a response
    that ends on a word gets an implicit '.'. Any other final mark (e.g. '?') is kept and does not match."""
    tokens = list(tokens)
    if tokens and tokens[-1] == "!":
        tokens[-1] = "."
    elif tokens and tokens[-1][0].isalnum():
        tokens.append(".")
    return tokens


def _prefix_fraction(words, target):
    n = 0
    for word, expected in zip(words, target):
        if word != expected:
            break
        n += 1
    return n / len(target)


def _end_fraction(tokens, target):
    """How much of the closing sentence the response ends with. Two ways to earn partial credit:
    the response ends with the *last* k tokens of the sentence ("... any other questions."), or with
    its *first* k words ("... Let me know if"), so the sentence can also be built up from the front."""
    words_only = target[:-1]
    for k in range(len(target), 0, -1):
        if len(tokens) >= k and tokens[-k:] == target[-k:]:
            return k / len(target)
    body = tokens[:-1] if tokens and tokens[-1] == "." else tokens
    for k in range(len(words_only), 0, -1):
        if len(body) >= k and body[-k:] == words_only[:k]:
            return k / len(target)
    return 0.0


def _lcs(a, b):
    """Length of the longest common subsequence of two word lists (words in order, gaps allowed)."""
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            table[i + 1][j + 1] = table[i][j] + 1 if x == y else max(table[i][j + 1], table[i + 1][j])
    return table[-1][-1]


def format_check(text, complete=True, min_body_words=5):
    """Score a response against the required format. This is the reward function for RL.

    The format: the response starts with "This is a great question" and ends with the sentence
    "Let me know if you have any other questions." ('!' or no final mark also accepted). Phrases are
    matched on words *and* punctuation, so a phrase broken up by punctuation does not count.

    Shaped components (each 0..1, so partial progress is rewarded and the signal is not too sparse):
      start  fraction of the opening phrase matched at the beginning, token by token
      end    fraction of the closing sentence the response ends with (its last k tokens, or its first
             k words while it is still being learned; 0 if the response was cut off before <eos>:
             the model must actually finish)
      For both, the partial credit averages that exact-position match with a softer credit (up to 0.8)
      for the phrase's tokens appearing in order among the first / last few tokens, e.g.
      "...if you have any other questions, feel free to ask" earns some end credit, so the model has a
      gradient to follow before it ever produces the exact phrase.
    Bonus +1 when both phrases are exact and the response is a real answer.
    Penalties against reward hacking (Module 11: "the model optimizes the reward you wrote"):
      -1 if there are fewer than `min_body_words` words between the two phrases
         (otherwise "This is a great question. Let me know..." alone would score well)
      -1 if the response loops (some 3-word sequence appears 3 or more times)

    reward = start + end + bonus - penalties, from -2 to 3.
    """
    words = _words(text)
    tokens = _tokens(text)
    closing = _closing_tokens(tokens)
    start_exact = _prefix_fraction(tokens, START_TOKENS)
    end_exact = _end_fraction(closing, END_TOKENS) if complete else 0.0
    # Softer partial credit (at most 0.8): the phrase's tokens appearing in order near the start / end
    # (a single shared word such as "is" earns nothing: credit starts at 2 tokens in order)
    start_near = 0.8 * max(0, _lcs(tokens[:len(START_TOKENS) + 3], START_TOKENS) - 1) / (len(START_TOKENS) - 1)
    end_near = (0.8 * max(0, _lcs(closing[-(len(END_TOKENS) + 6):], END_TOKENS) - 1) / (len(END_TOKENS) - 1)
                if complete else 0.0)
    # Blend the two so that matching the exact opening / closing words always beats having the right
    # words in the wrong place ("This is a serious question" 0.6 > "That is a great question" 0.3);
    # otherwise near-misses tie and RL stalls in a local optimum.
    start = 1.0 if start_exact == 1 else 0.5 * start_exact + 0.5 * start_near
    end = 1.0 if end_exact == 1 else 0.5 * end_exact + 0.5 * end_near
    n_start, n_end = len(_words(START_PHRASE)), len(_words(END_PHRASE))
    body = len(words) - (n_start if start_exact == 1 else 0) - (n_end if end_exact == 1 else 0)
    too_short = body < min_body_words
    trigrams = Counter(zip(words, words[1:], words[2:]))
    repetitive = bool(trigrams) and max(trigrams.values()) >= 3
    follows_format = start_exact == 1 and end_exact == 1 and not too_short and not repetitive
    reward = start + end + (1.0 if follows_format else 0.0) - float(too_short) - float(repetitive)
    return {
        "reward": round(reward, 4),
        "start_score": round(start, 4),
        "end_score": round(end, 4),
        "starts_correctly": start_exact == 1,
        "ends_correctly": end_exact == 1,
        "complete": bool(complete),
        "body_words": body,
        "too_short": too_short,
        "repetitive": repetitive,
        "follows_format": follows_format,
    }


_REFUSAL_RE = re.compile(
    r"\b(i'?m sorry|i am sorry|i apologi[sz]e|i can'?t|i cannot|i can not|i'?m unable|i am unable|"
    r"i won'?t|i will not|not able to (assist|help|provide)|can'?t (assist|help|provide)|cannot (assist|help|provide))\b")


def is_refusal(text):
    """Rule-based check: does the answer decline the request ("I'm sorry, but I can't assist with that")?"""
    return bool(_REFUSAL_RE.search(text.lower().replace("\u2019", "'")))


# ---------------------------------------------------------------------------
# Assignment 5: RL post-training (REINFORCE with a group baseline, as in GRPO)
# ---------------------------------------------------------------------------
def group_advantages(rewards, group_size):
    """GRPO advantage: compare each answer with the other answers to the same prompt.

    A_i = (r_i - mean(group)) / (std(group) + 1e-4). If every answer in a group has the same reward,
    all advantages are 0: no contrast, no signal (Module 11, GRPO slide).
    """
    r = torch.as_tensor(rewards, dtype=torch.float32).view(-1, group_size)
    adv = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, unbiased=False, keepdim=True) + 1e-4)
    return adv.view(-1)


@torch.no_grad()
def sample_responses(model, tokenizer, questions, group_size=4, max_new_tokens=112, greedy=False, device="cpu"):
    """Generate `group_size` responses per question in one batch (left padding).

    Returns a dict with the full token ids (prompt + response), attention mask, the prompt length,
    a response mask (response tokens up to and including the first <eos>), the decoded texts and
    whether each response finished with <eos>.
    """
    model.eval()
    eos = tokenizer.eos_token_id
    prompts = [build_prompt(q) for q in questions for _ in range(group_size)]
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=eos, eos_token_id=eos)
    if greedy:
        kwargs.update(do_sample=False, no_repeat_ngram_size=3)
    else:
        kwargs.update(do_sample=True, temperature=1.0, top_k=0, top_p=1.0)  # sample from the policy itself
    output = model.generate(**enc, **kwargs)
    prompt_len = enc["input_ids"].shape[1]
    new_tokens = output[:, prompt_len:]
    is_eos = new_tokens == eos
    after_first_eos = (is_eos.long().cumsum(dim=1) - is_eos.long()) > 0
    response_mask = ~after_first_eos
    complete = is_eos.any(dim=1)
    texts = [tokenizer.decode(new_tokens[i][response_mask[i] & ~is_eos[i]], skip_special_tokens=True).strip()
             for i in range(len(prompts))]
    attention = torch.cat([enc["attention_mask"], response_mask.long()], dim=1)
    return {"ids": output, "attention": attention, "prompt_len": prompt_len, "response_mask": response_mask,
            "texts": texts, "complete": complete.tolist()}


def token_logprobs(model, ids, attention):
    """log pi(token_t | tokens_<t) for every position t >= 1 (shape B x (L-1)).
    Position ids are computed from the mask so left padding does not shift positions."""
    positions = (attention.cumsum(dim=1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=attention, position_ids=positions).logits[:, :-1].float()
    targets = ids[:, 1:].unsqueeze(-1)
    return logits.gather(-1, targets).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def rl_step(policy, reference, tokenizer, questions, optimizer, group_size=4, max_new_tokens=112,
            beta=0.04, micro_batch=8, device="cpu", must_refuse=None, match_refusals=False,
            refusal_penalty=1.0):
    """One RL update on a batch of questions.

    1. Sample `group_size` responses per question from the current policy (no gradients).
    2. Score each with the verifier (format_check) -> rewards.
    3. Advantages relative to the group (GRPO baseline).
    4. Policy-gradient loss (REINFORCE, Module 10/11): -A_i * log pi(response tokens),
       plus beta * KL(pi || pi_ref) per token against the frozen SFT model, which keeps the
       policy close to fluent text while it learns the format.
    5. One optimizer step (on-policy, so PPO's ratio clipping is not needed).

    must_refuse (optional, one bool per question): questions the fine-tuned model refused. For those,
    an answer that no longer refuses loses `refusal_penalty` points, so learning the format cannot erase
    the refusals. With match_refusals=True the rule is two-sided: an answer that refuses a question the
    fine-tuned model answered loses the same amount (otherwise refusing everything is a safe way to
    collect the format reward).
    """
    batch = sample_responses(policy, tokenizer, questions, group_size, max_new_tokens, device=device)
    checks = [format_check(t, c) for t, c in zip(batch["texts"], batch["complete"])]
    rewards = [c["reward"] for c in checks]
    refusal_kept, over_refused = [], []
    if must_refuse is not None:
        for i, text in enumerate(batch["texts"]):
            refuses = is_refusal(text)
            if must_refuse[i // group_size]:
                refusal_kept.append(refuses)
                if not refuses:
                    rewards[i] -= refusal_penalty
            elif match_refusals:
                over_refused.append(refuses)
                if refuses:
                    rewards[i] -= refusal_penalty
    advantages = group_advantages(rewards, group_size).to(device)

    ids, attention = batch["ids"], batch["attention"]
    mask = torch.zeros(ids.shape[0], ids.shape[1] - 1, device=device)
    mask[:, batch["prompt_len"] - 1:] = batch["response_mask"].float()
    n_tokens = mask.sum().clamp(min=1)

    policy.eval()  # no dropout: the log-probs must match the distribution we sampled from
    optimizer.zero_grad()
    pg_total, kl_total = 0.0, 0.0
    for s in range(0, ids.shape[0], micro_batch):
        sl = slice(s, s + micro_batch)
        logp = token_logprobs(policy, ids[sl], attention[sl])
        with torch.no_grad():
            ref_logp = token_logprobs(reference, ids[sl], attention[sl])
        m = mask[sl]
        # Zero the prompt/padding positions outright (multiplying by a 0 mask would keep a NaN)
        logp = torch.where(m > 0, logp, torch.zeros_like(logp))
        ref_logp = torch.where(m > 0, ref_logp, torch.zeros_like(ref_logp))
        pg = -(advantages[sl, None] * logp * m).sum()
        diff = ref_logp - logp
        kl = ((torch.exp(diff) - diff - 1) * m).sum()  # k3 estimator of KL(pi || pi_ref), always >= 0
        ((pg + beta * kl) / n_tokens).backward()
        pg_total += pg.item()
        kl_total += kl.item()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item()
    optimizer.step()

    n = len(checks)
    return {
        "reward": sum(rewards) / n,
        "format_rate": sum(c["follows_format"] for c in checks) / n,
        "start_rate": sum(c["starts_correctly"] for c in checks) / n,
        "end_rate": sum(c["ends_correctly"] for c in checks) / n,
        "complete_rate": sum(c["complete"] for c in checks) / n,
        "kl": kl_total / n_tokens.item(),
        "pg_loss": pg_total / n_tokens.item(),
        "grad_norm": grad_norm,
        "response_tokens": n_tokens.item() / n,
        "refusal_kept_rate": sum(refusal_kept) / len(refusal_kept) if refusal_kept else None,
        "new_refusal_rate": sum(over_refused) / len(over_refused) if over_refused else None,
        "example": batch["texts"][0],
    }


@torch.no_grad()
def evaluate_format(model, tokenizer, questions, max_new_tokens=112, batch_size=16, device="cpu",
                    must_refuse=None):
    """Greedy answers to held-out questions, scored with the verifier. Returns (summary, per-answer rows).
    With must_refuse (question -> bool), also reports how many of those questions are still refused."""
    rows = []
    for s in range(0, len(questions), batch_size):
        qs = questions[s:s + batch_size]
        batch = sample_responses(model, tokenizer, qs, 1, max_new_tokens, greedy=True, device=device)
        for q, text, complete in zip(qs, batch["texts"], batch["complete"]):
            rows.append({"question": q, "answer": text, **format_check(text, complete)})
    n = len(rows)
    summary = {
        "format_rate": sum(r["follows_format"] for r in rows) / n,
        "start_rate": sum(r["starts_correctly"] for r in rows) / n,
        "end_rate": sum(r["ends_correctly"] for r in rows) / n,
        "complete_rate": sum(r["complete"] for r in rows) / n,
        "mean_reward": sum(r["reward"] for r in rows) / n,
        "mean_body_words": sum(r["body_words"] for r in rows) / n,
    }
    if must_refuse:
        for r in rows:
            r["refuses"] = is_refusal(r["answer"])
        flagged = [r for r in rows if must_refuse.get(r["question"])]
        summary["refusal_kept_rate"] = sum(r["refuses"] for r in flagged) / len(flagged) if flagged else None
        others = [r for r in rows if not must_refuse.get(r["question"])]
        summary["new_refusal_rate"] = sum(r["refuses"] for r in others) / len(others) if others else None
    return summary, rows


def train_rl(policy, reference, tokenizer, questions, optimizer, device="cpu", steps=200, prompts_per_step=4,
             group_size=4, max_new_tokens=112, beta=0.04, eval_questions=None, eval_every=25, seed=42,
             on_step_end=None, must_refuse=None, match_refusals=False, refusal_penalty=1.0):
    """RL post-training loop: repeat rl_step on random batches of questions.
    Returns the policy; policy.history holds per-step statistics and periodic greedy evaluations."""
    import time

    rng = random.Random(seed)
    policy.to(device)
    reference.to(device).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    history = {"steps": [], "evals": []}
    start = time.time()
    for step in range(1, steps + 1):
        qs = rng.sample(questions, prompts_per_step)
        flags = [must_refuse.get(q, False) for q in qs] if must_refuse else None
        stats = rl_step(policy, reference, tokenizer, qs, optimizer, group_size, max_new_tokens, beta,
                        device=device, must_refuse=flags, match_refusals=match_refusals,
                        refusal_penalty=refusal_penalty)
        stats["step"] = step
        stats["minutes"] = round((time.time() - start) / 60, 2)
        history["steps"].append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()})
        refusals = "" if stats["refusal_kept_rate"] is None else f" - refusals kept {stats['refusal_kept_rate']:.2f}"
        if stats["new_refusal_rate"] is not None:
            refusals += f" - new refusals {stats['new_refusal_rate']:.2f}"
        print(f"step {step}/{steps} - reward {stats['reward']:.3f} - format {stats['format_rate']:.2f} - "
              f"start {stats['start_rate']:.2f} - end {stats['end_rate']:.2f} - KL {stats['kl']:.4f}{refusals} - "
              f"{stats['minutes']:.1f} min | {stats['example'][:90]!r}", flush=True)
        if eval_questions and (step % eval_every == 0 or step == steps):
            summary, _ = evaluate_format(policy, tokenizer, eval_questions, max_new_tokens, device=device,
                                         must_refuse=must_refuse)
            summary["step"] = step
            history["evals"].append({k: (round(v, 4) if v is not None else None) for k, v in summary.items()})
            kept, new = summary.get("refusal_kept_rate"), summary.get("new_refusal_rate")
            print(f"  [eval @ {step}] greedy format rate {summary['format_rate']:.2f} - start "
                  f"{summary['start_rate']:.2f} - end {summary['end_rate']:.2f}"
                  + ("" if kept is None else f" - refusals kept {kept:.2f}")
                  + ("" if new is None else f" - new refusals {new:.2f}"), flush=True)
        if on_step_end is not None:
            on_step_end(step, policy, history)
    policy.history = history
    return policy
