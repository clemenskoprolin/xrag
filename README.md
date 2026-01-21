# xRAG
**Explainable Document Q&A System with Swappable Inference Backends**

xRAG is a local Retrieval-Augmented Generation (RAG) system designed to solve the "Black Box" problem of LLMs. Unlike standard chat-with-pdf tools, X-RAG implements an **"Auditor" architecture**: it forces the LLM to cite specific source chunks, verify relevance, and compute a hybrid confidence score before answering. It rejects anwers when there is insufficent evidence.

The system is engineered to be hardware-agnostic. It features a modular inference layer that allows developers to swap between **vLLM** serving (on NVIDIA) and local inference using **llama-cpp** (on macOS or other Laptops).

![Demo video](demo.gif)

## Architecture

```
┌──────────────────────┐   ┌──────────────────────┐   ┌────────────────────────────┐
│  PDF Documents       │ → │  Ingestion Pipeline  │ → │  Vector Database (Chroma)  │
│ (User Uploads)       │   │ Chunking + Embedding │   │ Stores Semantic Vectors    │
└──────────────────────┘   └──────────────────────┘   └────────────────────────────┘
                                                                    │
            ┌───────────────────────────────────────────────────────┘
            ▼
┌──────────────────────┐   ┌──────────────────────┐   ┌───────────────────────────┐
│  Hybrid Retriever    │ → │  X-RAG Controller    │ → │  Inference Engine         │
│ (Similarity Search)  │   │ Logic + Prompt Eng.  │   │ vLLM or Llama.cpp         │
└──────────────────────┘   └──────────────────────┘   └───────────────────────────┘
                                                                    │
            ┌───────────────────────────────────────────────────────┘
            ▼
┌──────────────────────┐   ┌──────────────────────┐   ┌────────────────────────────┐
│  Structured Output   │ → │  Validation Layer    │ → │  UI Dashboard (Streamlit)  │
│ JSON (Ans + Sources) │   │ Sanitize & Score     │   │ Citations + Confidence %   │
└──────────────────────┘   └──────────────────────┘   └────────────────────────────┘
```
* **Vector Space Projection**: Unstructured text is projected into a latent space using the `all-MiniLM-L6-v2` transformer model. Document indexing is handled via **ChromaDB**, utilizing Hierarchical Navigable Small World (HNSW) graphs for efficient Approximate Nearest Neighbor (ANN) search.
* **Similarity Metric**: Relevance is quantified using Cosine Similarity $S_C(A, B) = \frac{A \cdot B}{||A|| ||B||}$. A strict rejection threshold is applied to filter noise.
* **Neighbor Merging**: To solve context fragmentation, the system employs a spatial locality algorithm. If retrieved chunks are adjacent in the source document and satisfy $\Delta_{index} < \varepsilon$, they are topologically merged into a single coherent context block before inference.
* **Audit-Based Generation**: The LLM is constrained to a JSON schema, enforcing separation of reasoning, citation indices, and answer text.
* **Hybrid Confidence Scoring**: The final confidence metric is a weighted aggregate of retrieval density and generation probability: $$ C_{final} = \frac{\mu(S_{retrieval}) + C_{model}}{2} $$


## Features

* **Explainable RAG**: Every answer comes with exact source citations (Page & Section) and a reasoning trace.
* **Hybrid Confidence Scoring**: Combines vector retrieval similarity scores with the LLM's internal confidence to flag weak answers.
* **Hardware Agnostic**:
* **Mac/other Laptops**: Runs natively via `llama-cpp-python` (supports Metal).
* **Production/GPU**: Drop-in support for `vLLM` on NVIDIA GPUs.


* **Fail-Safe Logic**: Automatically rejects queries if retrieval similarity drops below a strict threshold (0.18), preventing hallucination on irrelevant topics.

## Getting Started

### Setting up the environment

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
uv init
uv sync
```

### Choose your Inference Backend

You must run *one* of the following servers in a separate terminal window before starting the app.

**Option A: vLMM for NVIDIA GPU / Linux**
This uses `vLLM` for high-throughput production serving.

1. Get a suitable model from [Huggingface](https://huggingface.co). E.g. Qwen2.5-Coder-7B-Instruct-bnb-4bit
2. Configure .env by uncommeting & replacing 
``# LLM_MODEL_NAME=unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit``
3. Run `uv add vllm` for addiationally adding vllm as a dependency.
3. Run the server script:
```bash
bash scripts/run_vllm.sh &
```

**Option B: llama-cpp best for Apple Silicon or other laptops**
This uses `llama-cpp-python` with Metal acceleration.

1. Download a suitable model from Huggingface(https://huggingface.co) and place it in `./models/`. E.g. Qwen2.5-14B-Instruct-Q4_K_M-GGUF
2. Configure .env by replacing 
``# MODEL_PATH=./models/qwen2.5-14b-instruct-q4_k_m.gguf``
3. Run the server:
```bash
uv run server_mac.py &
```

### Running the Application

Once the inference server is running (on port 8000), launch the user interface:
```bash
uv run streamlit run app.py
```

## Usage Workflow

1. **Upload**: Drag and drop PDF documents into the sidebar. Embbings will be generated and stored.
2. **Query**: Ask questions in natural language.
3. **Audit**: Expand the "Inspect Source Evidence" dropdown to verify the chunks used to generate the answer.

## Configuration

Environment variables can be set in `.env` to customize the pipeline:

```ini
DB_PATH=./vector_store
COLLECTION_NAME=xrag_docs
LLM_API_URL="http://localhost:8000/v1/chat/completions"

# --- For vLLM, use full HuggingFace path---
LLM_MODEL_NAME=unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit
LLM_API_KEY=EMPTY

# --- For Llama-cpp ---
MODEL_PATH=./models/qwen2.5-14b-instruct-q4_k_m.gguf
```