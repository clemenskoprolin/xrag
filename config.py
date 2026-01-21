import os
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---

# -- Vector Database --
DB_PATH = os.getenv("DB_PATH", "./vector_store")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "xrag_docs")

# -- Connection Details --

# If using vLLM or Llama-cpp, this might be "http://localhost:8000/v1/chat/completions"
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:8000/v1/chat/completions")

# vLLM requires the specific model name from HuggingFace (e.g., "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "mistral")
API_KEY = os.getenv("LLM_API_KEY", "EMPTY") # vLLM requires "EMPTY" if no key is set

# llam_cpp requires the local model path instead
LLAMA_MODEL_PATH = os.getenv("LLAMA_MODEL_PATH", "./models/qwen2.5-14b-instruct-q4_k_m.gguf")

# -- System Settings --
DATA_PATH="./data"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL_TEMP = 0.1 # use low temp for factual accuracy
SIMILARITY_THRESHOLD = 0.18