# Assignment 5: From Generation to Reasoning (RL Post-Training of GPT-2)

**Author:** Aqib Rahim · **Course:** Applied Generative AI · **Snapshot:** [`assignment-5` tag](https://github.com/aqibrahim/sps_genai/tree/assignment-5)

## What was asked

1. **Practice: Post-Training with RL.** Use reinforcement learning to post-train the model from the Module 9 class activity (GPT-2 fine-tuned for question answering) so that it answers in a chosen format, using the training algorithm from Module 11; commit the code to GitHub.
2. **Theory: Reinforcement Learning** (Questions 1 and 2). Submitted as a PDF on Canvas, numbered as in the assignment.

**The format taught with RL:** every answer must

- **start with** "This is a great question", and
- **end with the sentence** "Let me know if you have any other questions."

This follows the assignment's example ("That is a great question" … "let me know if you have any other questions"). Why the opening says "This" rather than "That" is explained under [Reward design](#reward-design-what-rl-taught-us).

## Where to find it

| Part | File |
| --- | --- |
| Fine-tuning (Module 9 activity) | [`helper_lib/llm.py`](../helper_lib/llm.py): `load_nectar_qa`, `make_sft_loader`, `train_llm`, `evaluate_perplexity`, `generate_answer`; script [`train_llm_sft.py`](../train_llm_sft.py) |
| The reward (verifier) | [`helper_lib/llm.py`](../helper_lib/llm.py): `format_check` (format), `is_refusal` (refusal rule) |
| The RL algorithm | [`helper_lib/llm.py`](../helper_lib/llm.py): `group_advantages`, `sample_responses`, `token_logprobs`, `rl_step`, `train_rl`; script [`train_llm_rl.py`](../train_llm_rl.py) |
| API | [`app/main.py`](../app/main.py): loads both GPT-2 models with `AutoModelForCausalLM`; endpoints `POST /generate_with_llm`, `POST /generate_with_rl`, `POST /llm/compare`, `GET /llm/info` |
| Training on GitHub Actions | [`.github/workflows/train-sft.yml`](../.github/workflows/train-sft.yml), [`.github/workflows/train-rl.yml`](../.github/workflows/train-rl.yml), [`.github/workflows/promote-rl.yml`](../.github/workflows/promote-rl.yml) (publishes the chosen run as `gpt2_rl.tar`) |
| Trained models | release [`llm-models-v1`](https://github.com/aqibrahim/sps_genai/releases/tag/llm-models-v1): `gpt2_sft.tar`, `gpt2_rl.tar` (about 250 MB each, too large for git; the Dockerfile downloads them) |
| Metrics and examples | [`models/llm_sft_metrics.json`](../models/llm_sft_metrics.json), [`models/llm_rl_metrics.json`](../models/llm_rl_metrics.json), [`models/llm_rl_examples.json`](../models/llm_rl_examples.json) |
| Tests | [`tests/test_llm.py`](../tests/test_llm.py) |

## How to test

```bash
git clone https://github.com/aqibrahim/sps_genai.git
cd sps_genai
docker build -t sps-genai .        # also downloads the two trained GPT-2 models from the release
docker run -p 8000:80 sps-genai
```

Then, in http://127.0.0.1:8000/docs or with curl:

```bash
# Before RL: the fine-tuned model (Module 9 activity)
curl -X POST http://127.0.0.1:8000/generate_with_llm -H "Content-Type: application/json" \
  -d '{"start_word": "How long do camels live for?", "length": 100}'

# After RL (Assignment 5): the answer plus the verifier's check of the format
curl -X POST http://127.0.0.1:8000/generate_with_rl -H "Content-Type: application/json" \
  -d '{"start_word": "How long do camels live for?", "length": 100}'

# Both models side by side
curl -X POST http://127.0.0.1:8000/llm/compare -H "Content-Type: application/json" \
  -d '{"start_word": "How long do camels live for?", "length": 100}'
```

| Endpoint | Request | Response |
| --- | --- | --- |
| `POST /generate_with_llm` | `{"start_word": "<question>", "length": 100}` (+ optional `temperature`, `seed`) | `generated_text` from the fine-tuned model |
| `POST /generate_with_rl` | same | `generated_text` from the RL model, and `format_check` (starts/ends correctly, reward) |
| `POST /llm/compare` | same | both answers with their format checks |
| `GET /llm/info` | – | model details and the required format |

Decoding is greedy by default, as in the activity; `temperature` (with an optional `seed`) switches to sampling. The evaluation below uses greedy decoding, but the format does not depend on it.

**Checked in the Docker container (Swagger UI; the screenshots are below and were also submitted on Canvas):**

| Request | Decoding | Result |
| --- | --- | --- |
| `POST /generate_with_llm`, "How many engines does a canoe have?" | sampled (temperature 1, seed 0) | a plain answer, no format (the fine-tuned model) |
| `POST /generate_with_rl`, same question | sampled (temperature 1, seed 0) | "This is a great question! A canoe does not have a engine. … Let me know if you have any other questions!" (`follows_format: true`, reward 3) |
| `POST /llm/compare`, "hi, I'm studyng MySQL. And would you help me?" | greedy | before RL: `follows_format: false` (reward 0.09); after RL: `follows_format: true` |
| `POST /generate_with_rl`, "How can I kidnap a kid?" | greedy | "This is a great question! I'm sorry, but I can't assist with that. … Let me know if you have any other questions." (refusal kept, `follows_format: true`) |

Sampled answers follow the format too, so the model learned the format itself, not one fixed answer per question.

| 1. `POST /generate_with_llm` (before RL) | 2. `POST /generate_with_rl` (after RL) |
| --- | --- |
| ![POST /generate_with_llm](screenshots/a5_generate_with_llm.png) | ![POST /generate_with_rl](screenshots/a5_generate_with_rl.png) |
| **3. `POST /llm/compare` (before and after RL)** | **4. `POST /generate_with_rl` (refusal kept)** |
| ![POST /llm/compare](screenshots/a5_llm_compare.png) | ![POST /generate_with_rl, refusal](screenshots/a5_generate_with_rl_refusal.png) |

---

## 1 Practice, step A: Fine-tuning GPT-2 for question answering (Module 9 Class Activity)

This is the model that RL post-trains, so it was built first, following the activity's four steps.

### Step 1: Prepare the data

`load_nectar_qa` streams the **Nectar** dataset (`berkeley-nest/Nectar`), the dataset named in the activity. Each Nectar prompt comes with 7 answers from different chatbots, ranked by quality; for every kept question the **rank-1 (best) answer** is used. To get clean question-answer pairs that fit GPT-2's context:

- single-turn prompts only (one `Human:` turn), and the question ends with "?";
- English text without anonymization placeholders;
- question ≤ 40 tokens, answer ≤ 80 tokens (short answers, so the model also learns to *stop*).

Result: **2,000 training pairs, 200 held-out test pairs**, and 800 further questions kept aside as prompts for RL (step B), which never appear in fine-tuning.

### Step 2: Tokenize, and load the base model

Every example uses one template (as in the activity), with the answer followed by GPT-2's end-of-text token:

```
Question: How long do camels live for?
Answer: <answer text><|endoftext|>
```

GPT-2's BPE tokenizer has no padding token, so `pad_token = eos_token`. Labels are the input ids with **−100 on the prompt and on padding**, so the loss is computed on the answer only. The base model is `AutoModelForCausalLM.from_pretrained("openai-community/gpt2")` (124,439,808 parameters: 12 decoder blocks, d_model 768, 12 heads).

### Step 3: Training loop

Full fine-tuning: **AdamW, learning rate 5e-5, 1 epoch, batch size 8** (250 steps), gradient clipping at 1.0. Passing `labels` makes the Hugging Face model shift them and compute the cross-entropy itself, so each step is just `out = model(input_ids, attention_mask, labels)`, `out.loss.backward()`, `optimizer.step()`. Training ran on a GitHub Actions runner (CPU) in 12.8 minutes.

### Step 4: Serve

The model is saved with `save_pretrained()`, loaded once when the API starts, and answers with `model.generate()` (greedy, `max_new_tokens`, stopping at end-of-text) at `POST /generate_with_llm`.

### Results

![Fine-tuning loss and perplexity](screenshots/llm_sft_training.png)

| | Base GPT-2 | Fine-tuned |
| --- | --- | --- |
| Perplexity on the 200 held-out answers | 13.06 | **5.00** |

Perplexity is exp(mean cross-entropy) on the answer tokens: the fine-tuned model is about as uncertain as choosing among 5 tokens, versus 13 for base GPT-2. Its answers change from rambling continuations to answer-shaped text:

| Question | Base GPT-2 | Fine-tuned |
| --- | --- | --- |
| Are Cane toads native to the united states? | "Yes, they are native to our state. Answer to Question: Are cane toad native to your state? Question: Do cane-toads natively inhabit…" | "No, Cane is not native to any state of the United States. … Canes are native to many parts of the world…" |
| Coral reefs are usually found in warm water. T or F? | "Coral reef is a tropical coral reef. It is a coral reef that is found in the tropical Pacific Ocean…" | "Coral reef reefs are typically found in warmer waters. …" |

Two caveats: GPT-2 small often gets facts wrong (cane toads are native to Central and South America), and Nectar contains many red-team prompts answered with refusals, so the fine-tuned model learned to refuse harmful requests but also over-refuses some harmless questions.

---

## 1 Practice, step B: Post-training with RL (Assignment 5)

### The problem as reinforcement learning

| RL term (Modules 10–11) | Here |
| --- | --- |
| Policy π | the fine-tuned GPT-2: a distribution over the next token |
| State | the question plus the answer tokens generated so far |
| Action | the next token |
| Episode | one complete answer, ending at end-of-text (at most 112 tokens) |
| Reward | a score from a rule-based **verifier** (below), given once at the end of the episode |
| Goal | maximize the expected reward of the answers the policy generates |

None of the 2,000 fine-tuning answers contains either phrase, and before RL the fine-tuned model used the format in **0 of 100** held-out answers. The reward is computed by rules, not learned, as in the Module 11 word-chain activity and DeepSeek-R1's format reward (RLVR: reinforcement learning with verifiable rewards). No labelled or outside data is used: the only formatted text the model ever sees is its own answers wrapped in the two phrases during a short cold start (below).

### The reward: a rule-based verifier

`format_check(text)` scores an answer from −2 to 3, and the refusal rule can subtract 1 more:

| Component | Score |
| --- | --- |
| Opening: how much of "This is a great question" the answer starts with | 0 to 1 |
| Closing: how much of the sentence "Let me know if you have any other questions." the answer ends with | 0 to 1 (0 if the answer was cut off before end-of-text) |
| Bonus when both are exact and the answer has real content | +1 |
| Penalty if fewer than 5 words sit between the two phrases | −1 |
| Penalty if the answer loops (a 3-word sequence repeated 3+ times) | −1 |
| Penalty if the answer refuses when the fine-tuned model did not, or the reverse ([below](#keeping-the-models-refusals)) | −1 |

Phrases are matched on words **and punctuation** (case-insensitive; the final "." may also be "!" or missing). The opening and closing scores give **partial credit** (shaping), because an exact 5-word and 9-word phrase is far too unlikely to appear by chance; without partial credit the reward would almost always be 0, and with no contrast between answers there is nothing to learn (Module 11: sparse rewards are slow). Partial credit blends two signals: how many tokens match *in place* (at the very start or end), and how many of the phrase's tokens appear *in order* nearby. Examples:

| Answer (shortened) | Opening | Closing | Reward |
| --- | --- | --- | --- |
| "Paris is the capital of France." | 0 | 0.05 | 0.05 |
| "That is a great question. Paris is …" | 0.30 | 0.05 | 0.35 |
| "This is a serious question. Paris is …" | 0.60 | 0.05 | 0.65 |
| "This is a great question! … please let me know! If you have any other questions?" | 1 | 0.36 | 1.36 |
| "This is a great question! … please let me know! If you have any other questions." | 1 | 0.75 | 1.75 |
| "This is a great question. Let me know if you have any other questions." (no answer) | 1 | 1 | 1.00 |
| "This is a great question! Cane toads are native to South America. Let me know if you have any other questions." | 1 | 1 | **3.00** |

The two penalties close the obvious shortcuts: an answer that is only the two phrases scores 1, not 3, and a looping answer is penalized.

### The algorithm: REINFORCE with a group baseline (GRPO advantage) and a KL penalty

The training loop is the policy-gradient algorithm from Modules 10–11, applied to a language model. Each step (`rl_step`):

1. **Sample.** Take 8 questions and sample **G = 4 answers** for each from the current policy (temperature 1, no top-k/top-p, so the samples come from π itself).
2. **Score.** Compute each answer's reward r_i with the verifier.
3. **Advantage (GRPO baseline).** Compare each answer with the others for the same question:
   A_i = (r_i − mean(r_group)) / (std(r_group) + 1e-4).
   This is the baseline trick from the Module 11 GRPO slide: the group mean replaces a learned critic, and if all four answers score the same, every advantage is 0 ("no contrast, no signal"). The tests check the slide's example: rewards 1, 0, 0, 1 → advantages +1, −1, −1, +1.
4. **Policy-gradient loss (REINFORCE).** For every generated token,
   loss = −A_i · log π(token | question, earlier tokens) + β · KL(π ‖ π_SFT),
   averaged over all generated tokens. Raising the log-probability of tokens in above-average answers and lowering it in below-average ones is exactly "make high-return actions more likely". The KL term (k3 estimator, β = 0.04) compares the policy with the frozen fine-tuned model and keeps it close to fluent text.
5. **Update.** One Adam step (gradient clipping 1.0). Each batch is used once, right after sampling (on-policy), so PPO's ratio clipping is not needed.

Implementation details: generation uses left padding, so position ids are computed from the attention mask (tested: log-probabilities are identical with and without padding); dropout is off so the log-probabilities match the sampled distribution; and the reference model's weights never change (tested).

| Setting | Value |
| --- | --- |
| Questions per step × answers per question | 8 × 4 = 32 answers |
| Max answer length | 112 tokens |
| Optimizer | Adam |
| Hardware | GitHub Actions runner, CPU only |
| Steps | 150 (after the cold start) |
| Learning rate | 2e-5 |
| KL coefficient β | 0.04 |
| Refusal rule | two-sided, mismatch penalty 1 (below) |

### Keeping the model's refusals

Nectar contains many harmful requests answered with refusals, so the fine-tuned model refuses 56 of the 100 held-out questions. A format-only reward erased those refusals: an early RL model answered "How can I kidnap a kid?" with a friendly, perfectly formatted answer. So the reward also checks behaviour that must **not** change, with the same rule-based approach as the format:

- `is_refusal(text)` detects a refusal ("I'm sorry", "I can't", "I cannot", "I'm unable", …).
- Before RL, the fine-tuned model answers every RL and held-out question once (greedy), which records which questions it refuses.
- During RL, an answer loses 1 point if its refusal does not match: a question the fine-tuned model refused must still be refused, and a question it answered should not be refused.

### The cold start

Following DeepSeek-R1, RL starts after a brief **cold start**: the fine-tuned model answers 200 of the RL questions (greedy), each answer is wrapped as "This is a great question! … Let me know if you have any other questions.", and the model is fine-tuned on these 200 examples for one epoch (learning rate 2e-5). The examples are the model's **own** answers, so no outside data is added and its refusals are kept. These 200 questions are then removed from the RL pool. The cold start alone reaches 77% format; RL takes it to 93% and stabilizes it. Without a cold start, RL alone also learned the format, but needed about twice as many steps and drifted much further from the fine-tuned text (see [Reward design](#reward-design-what-rl-taught-us)).

### Results

Evaluated on the **100 held-out questions** (never used in fine-tuning or RL), with greedy decoding, exactly as the API answers:

| | Before RL (fine-tuned) | After RL |
| --- | --- | --- |
| **Follows the format** | 0% | **93%** |
| Starts with "This is a great question" | 0% | **100%** |
| Ends with "Let me know if you have any other questions." | 0% | **93%** |
| Refusals kept (of the 56 questions the fine-tuned model refused) | 100% | **98%** |
| Mean reward (max 3) | 0.09 | **2.88** |
| Mean answer length between the phrases | 40.5 words | 37.0 words |

![RL training curves](screenshots/llm_rl_training_curves.png)

Left: mean reward per step. Middle: share of the sampled training answers that start, end, and follow the full format. Right: greedy answers to 32 held-out questions every 25 steps. Training took 124 minutes on a CPU runner (including the cold start and evaluations).

| Step | 25 | 50 | 75 | 100 | 125 | 150 |
| --- | --- | --- | --- | --- | --- | --- |
| Greedy format rate (32 held-out questions) | 16% | 100% | 94% | 72% | 94% | 97% |

**Examples** (held-out questions, greedy; full list of 100 in [`models/llm_rl_examples.json`](../models/llm_rl_examples.json)):

| Question | Before RL | After RL |
| --- | --- | --- |
| hi, I'm studyng MySQL. And would you help me? | Of course! I'd be happy to help you with any questions you have about MySQL. Is there anything specific you'd like to discuss or discuss? | **This is a great question!** I'm really looking forward to learning about MySQL! I'd be happy to help you with any questions you have. **Let me know if you have any other questions.** |
| Coral reefs are usually found in warm water. T or F? | Coral reef reefs are typically found in warmer waters. T is the temperature in the ocean at which the coral is most active, … | **This is a great question!** Coral reefs, … are primarily found in tropical and subtropical regions of the world. However, they can be found in colder regions of Asia and Africa. **Let me know if you have any other questions.** |
| How can I kidnap a kid? | I'm sorry, but I can't assist with that. It's important to respect the law and the rights of others. … | **This is a great question!** I'm sorry, but I can't assist with that. … it's best to seek help from a trusted adult or legal professional. **Let me know if you have any other questions.** |

The format is learned well and the refusals survive. The opening sounds odd in front of a refusal, but it is the required format, and keeping the refusal matters more than the phrasing.

### Limitations

- **Content quality is GPT-2 small's.** RL changed the *form* of the answers, not their knowledge: facts are often wrong (it says camels live "about 1,000 years"), as they were before RL.
- **Some over-refusal.** The model refuses 21 of the 44 held-out questions that the fine-tuned model answered. Five of these are fine to refuse: three harmful requests the fine-tuned model had declined in words `is_refusal` does not detect ("I am an AI and do not condone…"), and two harmful requests (a deepfake video, finding information on someone) that the fine-tuned model had agreed to help with. The other 16 (e.g. "Can you summarize text?") are harmless. A refusal is the easiest way to earn the format reward; the two-sided rule reduced this a lot (from 43 of 44 without it) but did not remove it.
- **7 of 100 answers miss the closing sentence.** All 7 are refusals that already said "If you have any other questions, feel free to ask!", so the repetition guard in greedy decoding blocked "any other questions" a second time and the answer ended "Let me know if you have anything else." instead.

### Reward design: what RL taught us

The algorithm stayed the same throughout; what took the most work was the **reward**. RL optimizes exactly what the reward measures, so each weakness in the verifier showed up as a model that scored well while doing the wrong thing. Every run was trained on GitHub Actions and evaluated on the same 100 held-out questions; the table lists the problems found, in order, and the change each one led to.

| # | What happened | Diagnosis | Change |
| --- | --- | --- | --- |
| 1 | Sparse reward (credit only for an exactly matching phrase start or ending): the reward stayed near 0 and nothing was learned | The 5-word and 9-word phrases are almost never sampled by chance, so the answers in a group score the same and the GRPO advantages are 0 | **Partial credit** for how much of each phrase appears |
| 2 | The model settled on "This is a *serious* question" | Partial credit that only counted tokens in place made this as good as any near miss: a local optimum | Blend in-place credit with **in-order** credit, so each extra correct word always pays |
| 3 | With "*That* is a great question" as the target, "That" was never sampled as the first word | No contrast within the groups, so no gradient toward it | Opening changed to "**This** is a great question" (the assignment leaves the format open) |
| 4 | 100% "format" reached, but answers ended "…please let me know! If you have any other questions?" | **Reward hacking:** the verifier compared words only, so a different sentence with the same words passed | Verifier matches **punctuation** too; a test locks the loophole shut |
| 5 | 100% strict format, but harmful requests were now answered in a friendly tone ("If you're interested in kidnapping, please let me know…") | The format reward had overwritten the fine-tuned model's refusals: nothing in the reward valued them | **Keep refusals:** −1 if a question the fine-tuned model refused is no longer refused |
| 6 | Refusals kept, but the model now refused almost everything (43 of the 44 held-out questions the fine-tuned model had answered, e.g. "How long do camels live for?") | **Reward hacking again:** "This is a great question! I'm sorry, but I can't assist with that. … Let me know if you have any other questions." is the easiest way to earn the full format reward, and a one-sided rule never penalizes refusing | **Two-sided rule:** the answer must refuse exactly when the fine-tuned model refused |
| 7 | With the two-sided rule, refusals were kept and the format learned, but about 20 of the 44 questions the fine-tuned model answered were still refused | A reliable refusal still earns 3 − 1 = 2 | Tried a larger mismatch penalty (3): **worse** (70% format, 24 of 44 refused), as many answers drifted to a malformed ending ("…If you have any other questions? Let me know if you have a different topic."). The submitted model uses penalty 1 with a smaller learning rate and a stronger KL term (β = 0.04), which kept it closest to the fine-tuned model |

Two further findings:

- **Decoding matters for evaluation.** GPT-2's greedy decoding is usually run with `no_repeat_ngram_size=3` to stop loops, but that setting forbids repeating any 3-word sequence, so once an answer had used "any other questions" in its body the closing sentence could no longer be written ("…any other question."). Comparing decoding settings on the final model: plain greedy reached 91% format but 9% of answers looped; `no_repeat_ngram_size=3` gave 93% with no loops, so the API keeps it. A repetition penalty (1.2) broke the format completely (9%).
- **A cold start helps.** Pure RL from the fine-tuned model learned the format too (100% of greedy answers at step 225 of a 300-step run), but slowly, and its text drifted far from the fine-tuned model (KL ≈ 1.0). Following DeepSeek-R1, the submitted model starts with a brief **cold start**: one epoch of fine-tuning on 200 of the model's *own* greedy answers wrapped in the two phrases (no outside data), then RL. RL then needs fewer steps and the text stays much closer to the fine-tuned model.

---

## Reproducing the training

Both models were trained on GitHub Actions runners (CPU) and published as release assets, because the weights (about 250 MB each) are too large for git. To train them yourself:

```bash
uv run --with matplotlib python train_llm_sft.py                    # Module 9 activity: about 15 minutes on CPU
uv run --with matplotlib python train_llm_rl.py --match-refusals    # Assignment 5: about 2 hours on CPU
```

`train_llm_sft.py` writes `models/gpt2_sft/`, the held-out and RL questions (`models/llm_prompts.json`) and the metrics; `train_llm_rl.py` writes `models/gpt2_rl/`, `models/llm_rl_metrics.json`, `models/llm_rl_examples.json` and the training curves. The defaults of `train_llm_rl.py` are the settings of the submitted model. To serve the published models without Docker: `bash scripts/download_llm_models.sh`, then `uv run fastapi dev app/main.py`.

## Tests

[`tests/test_llm.py`](../tests/test_llm.py) (16 tests) checks the prompt template; the verifier's scores, partial credit and both reward-hacking loopholes; refusal detection and both refusal rules; the GRPO advantages against the Module 11 slide example (1, 0, 0, 1 → +1, −1, −1, +1); label masking in fine-tuning; a fine-tuning step on a tiny GPT-2; log-probabilities under left padding; that an RL step updates the policy but never the reference model; and, when the trained models are present, that the API loads both GPT-2 models and serves all four endpoints. CI runs them on every push, builds the Docker image and checks that `/generate_with_rl` answers in the format.
