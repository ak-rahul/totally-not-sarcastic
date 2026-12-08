#!/usr/bin/env bash
# Train on a Kaggle GPU notebook in one cell.
#
#   !curl -sL https://raw.githubusercontent.com/ak-rahul/totally-not-sarcastic/main/scripts/kaggle.sh | bash
#
# Other config:   ... | bash -s -- deberta-v3-base
# Skip the push:  ... | PUSH=0 bash
#
# Notebook settings: Accelerator = GPU, Internet = on, Add-ons > Secrets > HF_TOKEN
# (write access) attached. Optionally add the danofer/sarcasm dataset as input;
# otherwise it is downloaded with kagglehub.
set -euo pipefail

CONFIG="${1:-roberta-base}"
REPO="${REPO:-https://github.com/ak-rahul/totally-not-sarcastic}"
BRANCH="${BRANCH:-main}"
PUSH="${PUSH:-1}"

cd /kaggle/working
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

[ -d totally-not-sarcastic ] || git clone -q --depth 1 -b "$BRANCH" "$REPO"
cd totally-not-sarcastic

# --no-sources keeps Kaggle's CUDA build of torch.
uv pip install --system --no-sources -q -e ".[train]"

if [ "$PUSH" = "1" ]; then
  sarcasm train "$CONFIG" --push
else
  sarcasm train "$CONFIG"
fi
