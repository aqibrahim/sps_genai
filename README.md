# SPS GenAI API – Assignments 1–5

[![CI](https://github.com/aqibrahim/sps_genai/actions/workflows/ci.yml/badge.svg)](https://github.com/aqibrahim/sps_genai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Tests: 93 passing](https://img.shields.io/badge/tests-93%20passing-brightgreen)
![Docker](https://img.shields.io/badge/docker-x86--64%20%7C%20arm64-blue)

**Author:** Aqib Rahim · **Course:** Applied Generative AI

**Verified on every push:** GitHub Actions runs the full test suite and builds the Docker image on x86-64 Linux, starts the container and queries the endpoints of every assignment (see [Continuous integration](#continuous-integration)). The image was also built and tested on Apple Silicon (arm64).

A FastAPI service with nine models:

| Model | What it does | Source |
| --- | --- | --- |
| **GPT-2, RL post-trained** | Answers questions in a fixed format ("This is a great question … Let me know if you have any other questions.") learned with reinforcement learning | Module 11 → **Assignment 5 (new)** |
| **GPT-2, fine-tuned** | Answers questions (GPT-2 fully fine-tuned on Nectar question-answer pairs) | Module 9 class activity (new) |
| **Diffusion model** | Generates CIFAR-10-style images by reverse diffusion (U-Net, DDIM) | Module 8 → Assignment 4 |
| **Energy-based model** | Generates CIFAR-10-style images by Langevin dynamics on a learned energy | Module 8 → Assignment 4 |
| **LSTM text generator** | Generates text in the style of *The Count of Monte Cristo* | Module 6/7 activity (new) |
| **MNIST GAN** | Generates new hand-written digits from random noise | Module 6 → Assignment 3 |
| **CIFAR-10 CNN classifier** | Classifies an uploaded image into one of 10 CIFAR-10 classes | Module 4 → Assignment 2 |
| **spaCy word embeddings** | Returns the 300-dimensional embedding vector for a query word | Module 2 → Assignment 1 |
| **Bigram text generator** | Generates text from a start word using bigram probabilities | Module 3 class activity |

---

## Assignments (grading guide)

Each assignment builds on the same API, so they share one repository. Every assignment has its own page and a tagged snapshot of the repo exactly as submitted.

| Assignment | Topic | New endpoints | Details and results | Snapshot |
| --- | --- | --- | --- | --- |
| **Assignment 5** | RL post-training of the fine-tuned GPT-2 to answer in a chosen format | `POST /generate_with_llm` (Module 9), `POST /generate_with_rl`, `POST /llm/compare`, `GET /llm/info` | [docs/ASSIGNMENT_5.md](docs/ASSIGNMENT_5.md) | [`assignment-5`](https://github.com/aqibrahim/sps_genai/tree/assignment-5) |
| **Assignment 4** | Diffusion and energy-based models (CIFAR-10), LSTM text generator | `GET`/`POST /diffusion/generate`, `GET`/`POST /ebm/generate`, `POST /generate_with_rnn`, `/diffusion/info`, `/ebm/info` | [docs/ASSIGNMENT_4.md](docs/ASSIGNMENT_4.md) | [`assignment-4`](https://github.com/aqibrahim/sps_genai/tree/assignment-4) |
| **Assignment 3** | GAN digit generator (MNIST) | `GET /gan/generate` (PNG), `POST /gan/generate` (JSON), `GET /gan/info` | [docs/ASSIGNMENT_3.md](docs/ASSIGNMENT_3.md) | [`assignment-3`](https://github.com/aqibrahim/sps_genai/tree/assignment-3) |
| **Assignment 2** | CNN image classifier (CIFAR-10) | `POST /classify`, `GET /classify/classes` | [docs/ASSIGNMENT_2.md](docs/ASSIGNMENT_2.md) | [`assignment-2`](https://github.com/aqibrahim/sps_genai/tree/assignment-2) |
| **Assignment 1** | spaCy word embeddings | `POST /embedding`, `GET /embedding/{word}`, `POST /similarity` | [docs/ASSIGNMENT_1.md](docs/ASSIGNMENT_1.md) | [`assignment-1`](https://github.com/aqibrahim/sps_genai/tree/assignment-1) |

The current `main` branch contains all assignments, so one `docker build` serves every endpoint.

---

## Quick start with Docker (recommended)

**Requirements:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and **running**. Nothing else is needed; Python, all libraries and the spaCy model are installed inside the image.

```bash
git clone https://github.com/aqibrahim/sps_genai.git
cd sps_genai
docker build -t sps-genai .
docker run -p 8000:80 sps-genai
```

- The first build takes several minutes (it downloads Python, CPU-only PyTorch, spaCy, the `en_core_web_md` model and the two trained GPT-2 models, about 500 MB, from this repository's [GitHub release](https://github.com/aqibrahim/sps_genai/releases/tag/llm-models-v1)). The other trained weights are already in `models/`, so no training is needed.
- The server is ready when the log shows: `Uvicorn running on http://0.0.0.0:80`
- Open **http://127.0.0.1:8000/docs** in a browser.
- Stop the server with **Ctrl+C**.

The container listens on port 80 internally; `-p 8000:80` maps it to port 8000 on your machine. The image works on both Intel/AMD (x86_64) and Apple Silicon (arm64) machines.

---

## Assignment 5: Post-training GPT-2 with reinforcement learning

The GPT-2 model fine-tuned for question answering in the Module 9 class activity (`POST /generate_with_llm`) is post-trained with **reinforcement learning** so that every answer starts with **"This is a great question"** and ends with **"Let me know if you have any other questions."** (`POST /generate_with_rl`).

| | |
| --- | --- |
| Algorithm (Module 11) | REINFORCE with the GRPO group baseline (4 sampled answers per question, advantages normalized within the group) and a KL penalty to the fine-tuned model, after a brief DeepSeek-R1-style cold start on the model's own answers |
| Reward | Rule-based verifier (`format_check`): partial credit for each phrase, a bonus for the exact format, penalties for empty or looping answers; plus a rule that keeps the fine-tuned model's refusals |
| Result (100 held-out questions) | Format followed **0% → 93%**; 98% of the fine-tuned model's refusals kept |

![RL training curves](docs/screenshots/llm_rl_training_curves.png)

```bash
curl -X POST http://127.0.0.1:8000/generate_with_rl -H "Content-Type: application/json" \
  -d '{"start_word": "How many engines does a canoe have?", "length": 100}'
curl -X POST http://127.0.0.1:8000/llm/compare -H "Content-Type: application/json" \
  -d '{"start_word": "How many engines does a canoe have?", "length": 100}'
```

The fine-tuning steps, the verifier, the algorithm, results and examples, and what went wrong along the way (two cases of reward hacking and how the reward was fixed): **[docs/ASSIGNMENT_5.md](docs/ASSIGNMENT_5.md)**.

---

## Assignment 4: Diffusion and energy-based models

| Model | Architecture | Training | Result |
| --- | --- | --- | --- |
| **Diffusion** (`UNet`, `DiffusionModel`) | U-Net noise predictor, sinusoidal time embedding, 32→16→8→4 with skip connections, 1.95M parameters | DDPM objective (MSE on the noise), cosine schedule, EMA weights, 15 epochs | Varied CIFAR-like scenes; sampled with DDIM in 50 steps |
| **Energy-based** (`EnergyModel`) | 4 strided convs + 2 linear layers with Swish, 77,793 parameters | Contrastive divergence with Langevin negatives and a replay buffer, 30 epochs | Langevin sampling lowers the energy of noise from 4.60 to 0.01; samples show CIFAR colour palettes and layouts |
| **LSTM** (`LSTMLanguageModel`) | Embedding 128 → 2-layer LSTM 256 → Linear, 4.77M parameters | Next-word cross-entropy on *The Count of Monte Cristo*, 10 epochs | Validation perplexity 123 |

| Diffusion samples (DDIM, 50 steps) | EBM replay-buffer samples (epoch 30) |
| --- | --- |
| ![](docs/screenshots/diffusion_samples_final.png) | ![](docs/screenshots/ebm_buffer_epoch_30.png) |

```bash
curl "http://127.0.0.1:8000/diffusion/generate?num_images=16&seed=42" -o diffusion.png
curl "http://127.0.0.1:8000/ebm/generate?num_images=16&seed=42" -o ebm.png
curl -X POST http://127.0.0.1:8000/generate_with_rnn -H "Content-Type: application/json" \
  -d '{"start_word": "the count", "length": 30, "seed": 1}'
```

Step-by-step walkthrough (noise schedule, U-Net, DDIM, Langevin dynamics with gradients on the input, contrastive divergence, LSTM), training curves, results and the Docker tests: **[docs/ASSIGNMENT_4.md](docs/ASSIGNMENT_4.md)**.

---

## Assignment 3: GAN for hand-written digits

### Architecture (`helper_lib/model.py`, `get_model("GAN")`)

**Generator** (`Generator`, 765,761 parameters)

| Layer | Configuration | Output shape |
| --- | --- | --- |
| Input | Noise vector | (B, 100) |
| Linear | 100 → 7·7·128 | (B, 6272) |
| Reshape | | (B, 128, 7, 7) |
| ConvTranspose2d | 128 → 64, kernel 4, stride 2, padding 1 | (B, 64, 14, 14) |
| BatchNorm2d + ReLU | | (B, 64, 14, 14) |
| ConvTranspose2d | 64 → 1, kernel 4, stride 2, padding 1 | (B, 1, 28, 28) |
| Tanh | pixels in [-1, 1] | (B, 1, 28, 28) |

**Discriminator** (`Discriminator`, 138,817 parameters)

| Layer | Configuration | Output shape |
| --- | --- | --- |
| Input | Image | (B, 1, 28, 28) |
| Conv2d + LeakyReLU(0.2) | 1 → 64, kernel 4, stride 2, padding 1 | (B, 64, 14, 14) |
| Conv2d | 64 → 128, kernel 4, stride 2, padding 1 | (B, 128, 7, 7) |
| BatchNorm2d + LeakyReLU(0.2) | | (B, 128, 7, 7) |
| Flatten | | (B, 6272) |
| Linear + Sigmoid | 6272 → 1, real/fake probability | (B, 1) |

### Training

MNIST images are scaled to [-1, 1] to match the generator's Tanh output. Each batch updates the discriminator on real images (label 1) and generated images (label 0), then updates the generator with the non-saturating loss (generated images labelled 1, as in the Module 6 lecture). Adam (lr 0.0002, betas 0.5/0.999), BCE loss, batch size 128, DCGAN weight initialization:

```bash
uv run --with matplotlib python train_gan_mnist.py   # 30 epochs by default
```

It saves `models/gan_generator.pth` (used by the API), `models/gan_discriminator.pth`, `models/gan_metrics.json`, sample grids from epochs 1, 5, 10, 20 and 30 (same fixed noise, to show progress) and the loss curves in `docs/screenshots/`.

### Results

After 30 epochs the generator produces recognizable digits from all ten classes (no mode collapse). Same noise at epochs 1 → 10 → 30:

| Epoch 1 | Epoch 10 | Epoch 30 |
| --- | --- | --- |
| ![](docs/screenshots/gan_epoch_01.png) | ![](docs/screenshots/gan_epoch_10.png) | ![](docs/screenshots/gan_epoch_30.png) |

Final D(x) = 0.886 on real digits and D(G(z)) = 0.114 on generated ones. Step-by-step walkthrough (shape calculations, training algorithm, design choices), per-epoch metrics, training curves and the Docker API tests: [docs/ASSIGNMENT_3.md](docs/ASSIGNMENT_3.md).

### Generate digits

**Browser:** open http://127.0.0.1:8000/gan/generate?num_images=16&seed=42 to see a PNG grid of 16 new digits. In Swagger (`/docs`), **GET /gan/generate** shows the image directly.

**curl:**

```bash
# PNG image
curl "http://127.0.0.1:8000/gan/generate?num_images=16&seed=42" -o digits.png

# JSON: base64 PNG plus the discriminator's "realness" score for each digit
curl -X POST http://127.0.0.1:8000/gan/generate \
  -H "Content-Type: application/json" \
  -d '{"num_images": 9, "seed": 42}'
```

| Parameter | Range | Meaning |
| --- | --- | --- |
| `num_images` | 1–64 (default 16) | number of digits, arranged in a square grid |
| `seed` | any integer (optional) | same seed → same digits; omit for new random digits |
| `scale` | 1–8 (default 4) | upscaling of the 28×28 digits so they are easy to see |

---

## Assignment 2: CNN image classifier

### Architecture (`helper_lib/model.py`, `get_model("CNN")`)

| Layer | Configuration | Output shape |
| --- | --- | --- |
| Input | RGB image | 3 × 64 × 64 |
| Conv2d | 16 filters, 3×3, stride 1, padding 1 | 16 × 64 × 64 |
| ReLU | | 16 × 64 × 64 |
| MaxPool2d | 2×2, stride 2 | 16 × 32 × 32 |
| Conv2d | 32 filters, 3×3, stride 1, padding 1 | 32 × 32 × 32 |
| ReLU | | 32 × 32 × 32 |
| MaxPool2d | 2×2, stride 2 | 32 × 16 × 16 |
| Flatten | | 8192 |
| Linear | 100 units | 100 |
| ReLU | | 100 |
| Linear | 10 units (CIFAR-10 classes) | 10 |

Total parameters: 825,398.

### Results

Trained for 10 epochs on the 50,000 CIFAR-10 training images (Apple M-series GPU, about 5 minutes):

| Metric | Value |
| --- | --- |
| **Test accuracy** (10,000 test images) | **69.70%** |
| Test loss | 0.8595 |
| Final training accuracy | 67.78% |

Test accuracy is slightly above training accuracy because the training images are randomly cropped and flipped (augmentation), which makes them harder than the unmodified test images. Full metrics: [`models/cifar10_cnn_metrics.json`](models/cifar10_cnn_metrics.json).

### Training

CIFAR-10 images are 32×32, so they are resized to 64×64 to match the required input size (with random crop and horizontal-flip augmentation during training). Training uses Adam (lr 0.001), cross-entropy loss and batch size 64:

```bash
uv run python train_cifar10.py              # 10 epochs by default
uv run python train_cifar10.py --epochs 15  # optional
```

The script downloads CIFAR-10 to `data/` (not committed), trains the CNN, evaluates it on the 10,000 test images, and writes:

- `models/cifar10_cnn.pth`: trained weights used by the API (committed, so the Docker image works without retraining)
- `models/cifar10_cnn_metrics.json`: test loss and accuracy
- `sample_images/`: one CIFAR-10 test image per class, for trying the API

### Detailed evaluation

`evaluate_cifar10.py` loads the trained model (no retraining) and measures per-class accuracy, a confusion matrix and the most common mistakes on the 10,000 test images:

```bash
uv run --with matplotlib python evaluate_cifar10.py
```

It saves `models/cifar10_cnn_evaluation.json` and the charts `docs/screenshots/confusion_matrix.png` and `docs/screenshots/per_class_accuracy.png`.

**Result:** best classes are ship (86.9%) and automobile (86.2%); hardest are cat (54.0%), deer (58.9%) and dog (59.9%). The most common mistake is dog → cat (198 images). Full table and interpretation: [docs/ASSIGNMENT_2.md](docs/ASSIGNMENT_2.md#detailed-evaluation).

![Per-class accuracy](docs/screenshots/per_class_accuracy.png)

### Classify an image

**Browser:** open http://127.0.0.1:8000/docs → **POST /classify** → **Try it out** → **Choose File** (e.g. `sample_images/cat.png`) → **Execute**.

**curl:**

```bash
curl -X POST "http://127.0.0.1:8000/classify?top_k=3" \
  -F "file=@sample_images/cat.png"
```

Response format:

```json
{
  "filename": "cat.png",
  "predicted_class": "cat",
  "class_index": 3,
  "confidence": 0.71,
  "top_predictions": [
    {"class": "cat", "probability": 0.71},
    {"class": "dog", "probability": 0.18},
    {"class": "frog", "probability": 0.04}
  ]
}
```

Any PNG or JPEG of any size works. Uploaded images are shrunk to 32×32 and upscaled to 64×64, the same way the training images were prepared. The model only knows the 10 CIFAR-10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck), so photos of other things are still assigned to the closest of these.

---

## Verified results

**Assignment 5:** on the 100 held-out questions, the RL model follows the format in 93% of answers (the fine-tuned model: 0%) and keeps 98% of its refusals. CI builds the Docker image, starts it and checks that `POST /generate_with_rl` answers in the format. Example from the RL model:

> **Q:** hi, I'm studyng MySQL. And would you help me?
> **A:** This is a great question! I'm really looking forward to learning about MySQL! I'd be happy to help you with any questions you have. Let me know if you have any other questions.

`POST /generate_with_rl` served from the Docker container, with the verifier's `format_check`:

![POST /generate_with_rl in Swagger](docs/screenshots/a5_generate_with_rl.png)

**Assignment 3:** `GET /gan/generate?num_images=16&seed=42`, served from the Docker container, returns 16 generated digits:

![GET /gan/generate in Swagger](docs/screenshots/gan_get_swagger.png)

**Assignment 2:** the CNN reaches **69.70% test accuracy** on CIFAR-10. Through the Docker container, `POST /classify` with `sample_images/cat.png` returns **cat** with 86.27% confidence:

![POST /classify response from the Docker container](docs/screenshots/classify_cat_docker.png)

**Assignment 1:** `POST /embedding` with `{"word": "king"}` returns the 300-dimensional vector:

![POST /embedding response](docs/screenshots/embedding_response.png)

Full results and screenshots: **[Assignment 5](docs/ASSIGNMENT_5.md)** · **[Assignment 4](docs/ASSIGNMENT_4.md)** · **[Assignment 3](docs/ASSIGNMENT_3.md)** · **[Assignment 2](docs/ASSIGNMENT_2.md)** · **[Assignment 1](docs/ASSIGNMENT_1.md)**.

---

## Testing the API

### Option A: Browser (Swagger UI)

1. Open **http://127.0.0.1:8000/docs**.
2. Click **POST /embedding** → **Try it out**.
3. Replace the request body with `{"word": "king"}` and click **Execute**.
4. Expected: response code **200** with `"dimension": 300` and a list of 300 numbers.

Quickest check: open **http://127.0.0.1:8000/embedding/apple** directly in the browser.

### Option B: Command line (curl)

**Word embedding** (Assignment 1 endpoint):

```bash
curl -X POST http://127.0.0.1:8000/embedding \
  -H "Content-Type: application/json" \
  -d '{"word": "king"}'
```

Expected response (vector shortened here):

```json
{
  "word": "king",
  "in_vocabulary": true,
  "dimension": 300,
  "embedding": [-0.6064, -0.5120, 0.0065, -0.2919, ...]
}
```

**Word similarity:**

```bash
curl -X POST http://127.0.0.1:8000/similarity \
  -H "Content-Type: application/json" \
  -d '{"word1": "king", "word2": "queen"}'
```

Expected: `{"word1": "king", "word2": "queen", "similarity": 0.38...}`

**Bigram text generation:**

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"start_word": "the", "length": 8}'
```

Expected (output is random, so it varies each call): `{"generated_text": "the count of monte cristo is a novel"}`

---

## Endpoints

| Method | Path | Request | Response |
| --- | --- | --- | --- |
| GET | `/` | – | `{"Hello": "World"}` (health check) |
| POST | `/embedding` | `{"word": "king"}` | `word`, `in_vocabulary`, `dimension`, `embedding` (list of 300 floats) |
| GET | `/embedding/{word}` | word in the URL | same as `POST /embedding` |
| POST | `/similarity` | `{"word1": "king", "word2": "queen"}` | cosine similarity between the two word vectors |
| GET | `/diffusion/generate` | query `num_images` (1–64), `steps` (5–1000, default 50), `seed`, `scale` | PNG grid of diffusion samples |
| POST | `/generate_with_llm` | `{"start_word": "How long do camels live for?", "length": 100}` | `generated_text`: the fine-tuned GPT-2's answer (Module 9 activity) |
| POST | `/generate_with_rl` | same as `/generate_with_llm` | `generated_text` from the RL model, plus `format_check` (the verifier's score: `follows_format`, `starts_correctly`, `ends_correctly`, `reward`) |
| POST | `/llm/compare` | same as `/generate_with_llm` | the answers before RL and after RL side by side, each with `format_check` |
| GET | `/llm/info` | – | base model, parameter count, prompt template and required format |
| POST | `/diffusion/generate` | `{"num_images": 9, "steps": 50, "seed": 42}` | `image_base64` (PNG) |
| GET | `/ebm/generate` | query `num_images`, `steps` (Langevin, default 200), `step_size`, `seed`, `scale` | PNG grid of Langevin samples |
| POST | `/ebm/generate` | `{"num_images": 9, "seed": 42}` | `image_base64`, `energy_before`, `energy_after` and their means |
| GET | `/diffusion/info`, `/ebm/info` | – | loaded models' layers and parameter counts |
| POST | `/generate_with_rnn` | `{"start_word": "the count", "length": 30, "temperature": 0.8, "seed": 1}` | LSTM-generated text |
| GET | `/gan/generate` | query `num_images` (1–64), `seed`, `scale` (1–8) | PNG image grid of generated digits |
| POST | `/gan/generate` | `{"num_images": 9, "seed": 42}` | `image_base64` (PNG), `discriminator_scores`, `image_shape` |
| GET | `/gan/info` | – | GAN architecture summary |
| POST | `/classify` | image file upload (form field `file`), optional `?top_k=1..10` | `predicted_class`, `class_index`, `confidence`, `top_predictions` |
| GET | `/classify/classes` | – | the 10 class names and the model's test accuracy |
| POST | `/generate` | `{"start_word": "the", "length": 10}` | `generated_text` (`length` must be 1–100) |

**Input rules and errors**

- `/embedding` accepts **one word**. Multi-word input such as `"two words"` returns **400** with `{"detail": "Please provide a single word."}`.
- `/classify` with a file that is not an image returns **400**; a missing file or `top_k` outside 1–10 returns **422**.
- If `models/cifar10_cnn.pth` is missing, `/classify` returns **503** with instructions to run the training script.
- Missing or invalid fields return **422** (FastAPI validation error).
- A word not in spaCy's vocabulary still returns **200**, with `"in_vocabulary": false` and an all-zero vector.

---

## How it works

- **Embeddings** (`app/embedding_model.py`): loads spaCy's `en_core_web_md` model once at startup. For a query word it returns the token's static 300-dimensional vector (`token.vector`). Similarity is the cosine similarity of two word vectors (`token.similarity`).
- **Bigram model** (`app/bigram_model.py`): tokenizes a small corpus, counts word pairs, and converts them to conditional probabilities P(next word | current word). Generation samples each next word from those probabilities, stopping early if a word has no known continuation.
- **CNN classifier** (`helper_lib/`, `app/image_classifier.py`): the Module 4 helper library holds the data loading, model definitions, training loop and evaluation. `train_cifar10.py` uses it to train the Assignment 2 CNN; the API loads the saved weights once at startup and runs inference on uploaded images.
- **GAN generator** (`helper_lib/`, `app/main.py`): `main.py` imports `Generator` and `Discriminator` from `helper_lib.model`, builds them with the Assignment 3 architecture, and loads the trained weights at startup; `helper_lib/generator.py` samples digits and turns them into PNG grids. In the same way, `main.py` builds the Assignment 2 `CNN` from `helper_lib.model` and passes it to `app/image_classifier.py` for preprocessing and prediction.
- **GPT-2 question answering** (`helper_lib/llm.py`, `app/main.py`): `main.py` loads both GPT-2 models with `AutoModelForCausalLM.from_pretrained` at startup. `helper_lib/llm.py` holds the Module 9 fine-tuning code (data, training loop, perplexity, generation), the rule-based verifier used as the RL reward, and the RL training loop (sampling a group of answers per question, GRPO advantages, KL penalty to the fine-tuned model).
- **API** (`app/main.py`): FastAPI routes with Pydantic request models for input validation.

PyTorch is installed from the official CPU-only index on Linux (inside Docker), which keeps the image smaller and needs no GPU on the grader's machine; macOS and Windows use the regular PyPI build. The spaCy model is pinned as a dependency in `pyproject.toml` and locked in `uv.lock`, so `uv sync` (and the Docker build) installs it automatically. No separate `python -m spacy download` step is needed.

---

## Project structure

```
sps_genai/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app: builds the helper_lib models, loads both GPT-2 models; endpoints
│   ├── image_classifier.py  # CIFAR-10 preprocessing and prediction (Assignment 2)
│   ├── embedding_model.py   # spaCy word-embedding model (Assignment 1)
│   └── bigram_model.py      # Bigram text generator (Module 3)
├── helper_lib/              # Reusable neural-network library (Module 4)
│   ├── llm.py               # GPT-2 fine-tuning (Module 9), format verifier and RL post-training (A5)
│   ├── data_loader.py       # CIFAR-10 and MNIST loaders and transforms
│   ├── model.py             # FCNN, CNN (A2), EnhancedCNN, VAE, GAN (A3), UNet/DiffusionModel, EnergyModel (A4), LSTM
│   ├── trainer.py           # Training loops (classifier and GAN)
│   ├── generator.py         # GAN, DDIM and Langevin sampling, text generation, image grids
│   ├── text.py              # Tokenizer, vocabulary, next-word dataset
│   ├── evaluator.py         # Test loss and accuracy
│   └── utils.py             # Save/load model, device selection
├── models/
│   ├── gan_generator.pth    # Trained GAN generator (and discriminator, metrics)
│   ├── cifar10_cnn.pth      # Trained CNN weights
│   ├── cifar10_cnn_metrics.json
│   └── llm_*.json           # GPT-2 fine-tuning and RL metrics, held-out questions, before/after answers
├── sample_images/           # One CIFAR-10 test image per class
├── train_llm_sft.py         # Fine-tunes GPT-2 on Nectar question answering (Module 9 activity)
├── train_llm_rl.py          # RL post-training of the fine-tuned GPT-2 (Assignment 5)
├── scripts/download_llm_models.sh # Downloads the trained GPT-2 models from the GitHub release
├── train_diffusion_cifar10.py # Trains the diffusion model (Assignment 4)
├── train_ebm_cifar10.py     # Trains the energy-based model (Assignment 4)
├── train_lstm_text.py       # Trains the LSTM text generator (Module 6/7 activity)
├── train_gan_mnist.py       # Trains the GAN on MNIST (Assignment 3)
├── train_cifar10.py         # Trains the CNN and saves it to models/
├── evaluate_cifar10.py      # Per-class accuracy and confusion matrix
├── tests/                   # pytest: architecture, helper library, API endpoints
├── .github/workflows/       # CI (tests, Docker build, API checks); GPT-2 fine-tuning and RL training runs
├── Dockerfile
├── pyproject.toml           # Dependencies (CPU-only PyTorch on Linux/Docker)
├── uv.lock
├── probability_solutions.py # Assignment 1 Part 2 calculation checks
├── docs/                    # ASSIGNMENT_1/2/3/4/5.md, screenshots
└── README.md
```

---

## Automated tests

The `tests/` folder (93 tests, **all passing**) checks the CNN (Assignment 2) and the GAN generator and discriminator (Assignment 3) layer by layer against the assignment specs, the GPT-2 fine-tuning, the RL reward and RL step (Assignment 5, [`tests/test_llm.py`](tests/test_llm.py)), the helper library, and every API endpoint (including error cases):

```bash
uv run --with pytest pytest -v
```

`--with pytest` adds pytest only for this command, so it is not installed in the Docker image.

---

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs automatically on every push, on GitHub's x86-64 Linux machines, independently of the development machine:

| Job | What it checks |
| --- | --- |
| **Tests (pytest)** | Installs the exact locked dependencies (`uv sync --frozen`) downloads the trained GPT-2 models and runs all 93 tests |
| **Docker build and API check** | Builds the Docker image from scratch, starts the container, and queries `POST /embedding` (A1), `POST /generate` (Module 3), `POST /classify` with `sample_images/cat.png` (A2), and `GET`/`POST /gan/generate` (A3), the A4 generators, and `POST /generate_with_llm`, `POST /generate_with_rl` and `POST /llm/compare` (A5, checking that the RL answer follows the format); fails if any endpoint does not return a valid response |

Results: [Actions tab](https://github.com/aqibrahim/sps_genai/actions/workflows/ci.yml). The Docker job also saves the generated digit grid as a downloadable artifact.

---

## Running without Docker (optional)

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12+.

```bash
uv sync
uv run fastapi dev app/main.py
```

Then open http://127.0.0.1:8000/docs.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `failed to connect to the docker API` / `Cannot connect to the Docker daemon` | Docker Desktop isn't running. Open it and wait until the whale icon stops animating, then retry. |
| `docker build requires 1 argument` | Add the `.` at the end: `docker build -t sps-genai .` |
| `port is already allocated` | Port 8000 is in use. Run on another port: `docker run -p 8001:80 sps-genai`, then open http://127.0.0.1:8001/docs |
| Page doesn't load right after `docker run` | Wait for the `Uvicorn running` log line; the spaCy model takes a few seconds to load. |
| `/gan/generate` returns 503 | `models/gan_generator.pth` is missing. Run `uv run python train_gan_mnist.py`, then rebuild the Docker image. |
| `/generate_with_llm` or `/generate_with_rl` returns 503 | The GPT-2 models were not downloaded. Run `bash scripts/download_llm_models.sh` (or rebuild the Docker image, which downloads them). |
| `/classify` returns 503 | `models/cifar10_cnn.pth` is missing. Run `uv run python train_cifar10.py`, then rebuild the Docker image. |
| `"in_vocabulary": false` | The word isn't in spaCy's vocabulary. Try a common English word such as `king`, `apple` or `computer`. |
