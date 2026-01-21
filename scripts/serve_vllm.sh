#!/bin/bash

# Load environment variables
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

MODEL_NAME=${LLM_MODEL_NAME:-"mistralai/Mistral-7B-Instruct-v0.3"}
API_KEY=${LLM_API_KEY:-"EMPTY"}

echo "Starting vLLM Server..."
echo "Model: $MODEL_NAME"

uv run python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_NAME" \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype auto \
    --api-key "$API_KEY"