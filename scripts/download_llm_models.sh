#!/usr/bin/env bash
# Download the trained GPT-2 models (Module 9 activity and Assignment 5) into models/ for running the API
# without Docker. The Docker build does this automatically.
set -e
URL=https://github.com/aqibrahim/sps_genai/releases/download/llm-models-v1
cd "$(dirname "$0")/../models"
for m in gpt2_sft gpt2_rl; do
  echo "Downloading $m ..."
  curl -fL "$URL/$m.tar" | tar -x
done
echo "Done: models/gpt2_sft and models/gpt2_rl"
