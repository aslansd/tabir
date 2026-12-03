# tabir

**tabir** (Persian: **تعبیر** *ta'bīr* · Turkish: **tabir** · Azerbaijani: **təbir** — *interpretation, decoding hidden meaning*) is an on-device causal mechanistic interpretability workstation and benchmark harness for **Gemma 3** models and **Gemma Scope 2** JumpReLU Sparse Autoencoders, backed by immutable **`daftar`** provenance tracking.

Unlike static feature-browser dashboards or ephemeral research notebooks, **tabir** runs PyTorch forward hooks directly on your local machine (Apple Silicon MPS, CUDA, or CPU), decomposes token-level activations into sparse latents, executes **error-preserving causal interventions** (clamping, additive steering, scaling, zero/mean ablation, Logit Lens trajectories, and clean-vs-corrupted Activation Patching), indexes and labels features locally with **EmbeddingGemma 2** and **Ollama**, routes natural-language commands through **FunctionGemma (270M)**, audits SAEs quantitatively via the 4-axis **ScopeBench** faithfulness suite and representation geometry diagnostics, serves an interactive **zero-CDN localhost workstation UI**, and logs every checkpoint hash, hook point, and metric into a reproducible `daftar` audit trail.

---

## Core Capabilities

| Step | Status | Capability |
| :--- | :--- | :--- |
| **1. Hook Harness & JumpReLU SAE Engine** | **Implemented** | PyTorch forward hooks on Gemma 3 (`resid_post`, `attn_out`, `mlp_out`), native JumpReLU SAE loader (`params.safetensors` & `.npz`), error-preserving splicing, token-level tracing, and multi-prompt reconstruction / CE-recovery audits. |
| **2. Causal Intervention Lab** | **Implemented** | Feature clamping, additive decoder steering, scaling, zero/mean ablation with KL/JS divergence and greedy rollouts, layer-by-layer Logit Lens trajectories (baseline vs. steered), and denoising/noising Activation Patching across `(layer, position)` grids and single SAE latents. |
| **3. Semantic Dictionary, Local Auto-Interp & Lab Router** | **Implemented** | Local LanceDB + **EmbeddingGemma 2** ($256$-d Matryoshka) semantic feature dictionary, lightweight JSON label cache auto-merged into traces and patches, corpus-grounded local **Auto-Interp** with decoder logit-boost projections via loopback **Ollama**, and **FunctionGemma (270M)** validated tool dispatch. |
| **4. ScopeBench Causal Faithfulness & Representation Geometry** | **Implemented** | 4-axis quantitative auditing (**Necessity**, **Sufficiency**, **Selectivity / Control KL**, **Reconstruction Fidelity**) across IOI, Factual Recall, Negation, and Refusal/Sycophancy minimal pairs, plus centered **Linear CKA** (layer-by-layer and steered drift), **Participation Ratio**, and SAE cross-domain **Polysemanticity** diagnostics. |
| **5. Zero-CDN Workstation UI, FastAPI Server & Packaging** | **Implemented** | Thread-safe localhost (`127.0.0.1`) FastAPI server (`tabir serve`), zero-CDN split-pane HTML/SVG interactive workbench (Token Microscope, Steering Deck, Logit Lens chart, Patching heatmap, ScopeBench & CKA dashboard, Feature Search, FunctionGemma command bar, artifact browser), Docker containerization, and GitHub Actions CI + PyPI OIDC publishing. |

---

## Installation

`tabir` isolates heavy ML, vector-store, LLM client, and web server dependencies into optional extras so the core CLI and mock circuit remain lightweight and fast to test:

```bash
# Core CLI + deterministic offline mock circuit (zero model downloads)
uv sync --extra dev

# Full local workstation stack (PyTorch hooks + LanceDB/EmbeddingGemma 2 + Ollama + FastAPI UI)
uv sync --extra torch --extra search --extra ollama --extra api --extra dev
```

Available extras: `torch`, `search`, `ollama`, `api`, `all`, `dev`.

---

## Quickstart

### 1. Offline Smoke Run & Interactive UI (Deterministic Mock Backends)

```bash
uv run --no-sync ruff check src tests
uv run --no-sync pytest -v

# Step 1: Tracing & reconstruction fidelity audit
uv run --no-sync tabir trace "The Eiffel Tower is located in France"
uv run --no-sync tabir reconstruct-audit

# Step 2: Causal Intervention Lab
uv run --no-sync tabir steer "The Eiffel Tower is located in" --feature 1 --value 8.0 --mode add --max-new-tokens 4
uv run --no-sync tabir ablate "The Eiffel Tower is located in France" --feature 0 --mode zero
uv run --no-sync tabir logit-lens "The Eiffel Tower is located in" --target Tokyo --feature 1 --value 9.0 --mode clamp
uv run --no-sync tabir patch \
  --clean "The Eiffel Tower is located in" \
  --corrupt "The Tokyo Tower is located in" \
  --target Paris --foil Tokyo --with-sae

# Step 3: Local Auto-Interp, LanceDB Semantic Search & Tool Router
uv run --no-sync tabir autointerp --top-n 6 --explainer mock --embed-backend mock
uv run --no-sync tabir search-features "geography france paris" --embed-backend mock
uv run --no-sync tabir ask "Steer feature 1 by 8.0 on 'The Eiffel Tower is located in'" --router mock

# Step 4: Representation Geometry & ScopeBench 4-Axis Causal Faithfulness
uv run --no-sync tabir geometry --feature 1 --value 6.0 --mode scale
uv run --no-sync tabir eval

# Step 5: Launch Zero-CDN Interactive Workstation UI at http://127.0.0.1:8765
uv run --no-sync tabir serve --subject mock --port 8765

uv run --no-sync daftar list
```

### 2. Real Local Gemma Stack on Apple Silicon MPS

One-time online provisioning (downloads ~575 MB for `unsloth/gemma-3-270m`, ~84 MB for one layer-9 `16k` Gemma Scope 2 SAE, and a local EmbeddingGemma model; pull Ollama models once via `ollama pull`):

```bash
uv run --no-sync tabir fetch-subject \
  --repo-id unsloth/gemma-3-270m \
  --out-dir models/gemma-3-270m

uv run --no-sync tabir fetch-sae \
  --repo-id google/gemma-scope-2-270m-pt \
  --site resid_post \
  --layer 9 \
  --width 16k \
  --l0 medium

uv run --no-sync tabir fetch-embedder --out-dir models/embeddinggemma-2
ollama pull gemma3:4b
ollama pull functiongemma
```

Run completely offline once cached locally:

```bash
SAE_PATH="saes/google__gemma-scope-2-270m-pt/resid_post/layer_9_width_16k_l0_medium/params.safetensors"
EMBED_DIR="models/embeddinggemma-2"

# Step 1: Trace & SAE reconstruction audit
uv run --no-sync tabir trace "The Eiffel Tower is located in" \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH"

uv run --no-sync tabir reconstruct-audit \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH"

# Step 2: Logit Lens, Denoising Activation Patching & Surgical Ablation
uv run --no-sync tabir logit-lens "The Eiffel Tower is located in" \
  --target " Paris" --subject gemma --subject-path models/gemma-3-270m

uv run --no-sync tabir patch \
  --clean "The Eiffel Tower is located in" \
  --corrupt "The Tokyo Tower is located in" \
  --target " Paris" --foil " Tokyo" --with-sae \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH"

uv run --no-sync tabir ablate "The Eiffel Tower is located in" \
  --feature 599 --feature 172 --max-new-tokens 10 \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH"

# Step 3: Explain causal latents locally, search by concept, and dispatch via FunctionGemma
uv run --no-sync tabir autointerp \
  --feature 15055 --feature 368 --feature 599 --feature 172 \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH" \
  --explainer ollama --explainer-model gemma3:4b \
  --embed-backend embeddinggemma2 --embed-model-dir "$EMBED_DIR"

uv run --no-sync tabir search-features "Paris Eiffel France" \
  --embed-backend embeddinggemma2 --embed-model-dir "$EMBED_DIR"

uv run --no-sync tabir ask "Search features related to France and Paris" \
  --router functiongemma \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH" \
  --embed-backend embeddinggemma2 --embed-model-dir "$EMBED_DIR"

# Step 4: Layer-wise CKA / Participation Ratio / Polysemanticity & ScopeBench Audit
uv run --no-sync tabir geometry \
  --feature 15055 --value 250.0 --mode add \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH"

uv run --no-sync tabir eval \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH"

# Step 5: Launch the Localhost Interactive Workstation UI backed by Gemma 3 270M + Gemma Scope 2
uv run --no-sync tabir serve \
  --host 127.0.0.1 --port 8765 \
  --subject gemma --subject-path models/gemma-3-270m --sae "$SAE_PATH" \
  --embed-backend embeddinggemma2 --embed-model-dir "$EMBED_DIR" \
  --router functiongemma
```

*(Cached feature labels created by `tabir autointerp` or `tabir index-features` automatically populate inline during subsequent `tabir trace`, `tabir patch`, `tabir geometry`, `tabir eval`, and Web UI runs. You can also pass custom minimal-pair tasks to `tabir eval --suite-file tasks.jsonl`.)*

### 3. Packaging & Docker

```bash
# Build sdist and wheel (bundles src/tabir/static/index.html)
uv build

# Build and run the offline-capable container image
docker build -t tabir:latest .
docker run --rm -p 8765:8765 \
  -v "$(pwd)/tabir_workspace:/app/tabir_workspace" \
  tabir:latest
```

---

## Verified Local Benchmarks (Apple Silicon MPS)

Measured locally on **Gemma 3 270M** ($d_{\text{model}} = 640$, $18$ layers) hooked at `L9.resid_post` with **Gemma Scope 2** (`layer_9_width_16k_l0_medium`, $d_{\text{sae}} = 16{,}384$):

### Step 1: SAE Reconstruction Fidelity Audit

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **Mean $L_0$ Sparsity** | `68.34` | Active features per token out of $16{,}384$ ($0.42\%$ density) |
| **Explained Variance ($R^2$)** | `0.9996` | Variance of `L9.resid_post` activations captured by SAE |
| **Mean Cosine Similarity** | `0.9984` | Directional fidelity between $x$ and $\hat{x}$ |
| **Clean Cross-Entropy Loss** | `3.4859 nats` | Unmodified forward pass across $53$ evaluation tokens |
| **Reconstructed CE Loss** | `3.5546 nats` | Replacing `L9.resid_post` with SAE reconstruction $\hat{x}$ |
| **Zero-Ablation CE Loss** | `12.4766 nats` | Replacing `L9.resid_post` with zeros |
| **CE Loss Recovered** | `99.24%` | $(\mathcal{L}_{\text{zero}} - \mathcal{L}_{\text{SAE}}) / (\mathcal{L}_{\text{zero}} - \mathcal{L}_{\text{clean}})$ |

### Step 2: Causal Lab Findings (`"The Eiffel Tower is located in"`)

* **Logit Lens Emergence (`lens-5e9fae68f7`):** At the final token (`' in'`), `' Paris'` stays below $0.01\%$ (rank $> 3{,}600$) through `L0`–`L10`, enters rank $50$ ($0.16\%$) at `L11`, jumps to rank $2$ ($36.20\%$) at `L12`, and locks in as rank $1$ from `L13` ($62.48\%$) to `L16` ($83.91\%$) and `L17` ($66.17\%$).
* **Denoising Activation Patching (`patch-098c08cb90`, `' Paris'` vs `' Tokyo'`):** Clean logit diff $+8.812$, corrupted logit diff $-8.688$. Patching cleanly resolves two-stage information flow: early layers `L0`–`L3` localize at entity position `pos 2 (' Eiffel')` ($+92.5\%$ to $+102.1\%$ recovery), while late layers `L12`–`L17` localize at final position `pos 6 (' in')` ($+97.5\%$ to $+103.9\%$ recovery). Single-latent SAE patching at `L9` isolates feature `#15055` recovering $+17.5\%$ of the full logit diff on its own, followed by `#368` ($+5.4\%$) and `#362` ($+3.2\%$).
* **Surgical Zero-Ablation (`int-b60c819c56`, `#599` & `#172` at `L9`):** Preserves factual recall with minimal distribution drift ($D_{\text{KL}} = 0.0311\text{ nats}$, $D_{\text{JS}} = 0.0078$), selectively demotes idiomatic prepositional continuations (`' accordance'`, `' terms'`, `' relation'`, $\Delta\text{logit} \approx -3.4$ to $-3.6$), and shifts greedy continuation from repetitive `"The Eiffel Tower is a"` to `"It is the tallest building in"`.

### Steps 3–5: Automated Verification Suite

* **Automated Test Suite (`pytest -v`):** All $13$ unit and integration tests across Steps 1–5 cover JumpReLU math, error-preserving splicing, steering, ablation, Logit Lens, activation/feature patching, idempotent LanceDB feature indexing, semantic concept and neighbor-feature search, JSON label caching, validated 6-tool `LabDispatcher` execution, centered Linear CKA invariances, Participation Ratio, steered representation drift, SAE cross-domain polysemanticity, 4-axis ScopeBench JSON/Markdown scorecard generation, zero-CDN HTML verification, and end-to-end FastAPI workstation endpoints.

---

## Architecture & Provenance

Every `tabir` CLI command and Web UI action writes validated JSON (and Markdown for ScopeBench) artifacts under `tabir_workspace/` (`traces/`, `audits/`, `interventions/`, `logit_lens/`, `patching/`, `autointerp/`, `dictionary/`, `lancedb/`, `geometry/`, `evals/`) and logs an immutable `daftar` run (`tabir.trace.prompt`, `tabir.audit.reconstruction`, `tabir.intervention.run`, `tabir.logit_lens.run`, `tabir.patching.grid`, `tabir.dictionary.upsert`, `tabir.autointerp.run`, `tabir.router.dispatch`, `tabir.geometry.analyze`, `tabir.eval.scopebench`). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for mathematical definitions, REST API contracts, and module architecture.

## License

Apache-2.0