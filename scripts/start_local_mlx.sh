#!/usr/bin/env bash
# Launch a fast local Apple Silicon MLX OpenAI-compatible server for DeepDebater 2.0.
# Usage:
#   ./scripts/start_local_mlx.sh [model_id] [port]
# Example:
#   ./scripts/start_local_mlx.sh mlx-community/Qwen3.6-35B-A3B-4bit 8080

set -euo pipefail

MODEL="${1:-mlx-community/Qwen3.6-35B-A3B-4bit}"
PORT="${2:-8080}"

# Prefer the newest mlx_lm.server on the machine (supports Qwen3.5 / Qwen3.6 natively)
MLX_BIN=""
for cand in \
  "$(command -v mlx_lm.server 2>/dev/null || true)" \
  "$HOME/.cache/uv/environments-v2/titan-daemon-"*"/bin/mlx_lm.server" \
  "$HOME/.venv-vllm-metal/bin/mlx_lm.server"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    MLX_BIN="$cand"
    break
  fi
done

if [[ -z "$MLX_BIN" ]]; then
  echo "Error: mlx_lm.server not found. Install with: pip install 'mlx-lm>=0.32'"
  exit 1
fi

echo "Starting DeepDebater local MLX server:"
echo "  Binary : $MLX_BIN"
echo "  Model  : $MODEL"
echo "  URL    : http://127.0.0.1:${PORT}/v1"

exec "$MLX_BIN" \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --chat-template-args '{"enable_thinking": false}' \
  --max-tokens 4096
