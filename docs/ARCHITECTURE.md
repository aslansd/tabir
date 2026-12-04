# tabir Architecture (Steps 1–5)

`tabir` is a modular causal mechanistic interpretability workstation and benchmark harness. Heavy ML, vector-database, LLM client, and web server libraries (`torch`, `transformers`, `safetensors`, `huggingface-hub`, `lancedb`, `pyarrow`, `sentence-transformers`, `ollama`, `fastapi`, `uvicorn`) are lazy-imported inside backend and server modules so the core schema, JumpReLU NumPy engine, causal engines, representation geometry module, ScopeBench evaluator, CLI, and `daftar` provenance layer run with minimal dependencies and fast unit tests.

## 1. Module Layout

```text
tabir/
├── pyproject.toml                        # Modular extras: [torch], [search], [ollama], [api], [all], [dev]
├── Dockerfile                            # Offline-capable container image mounting local models/saes/workspace
├── .dockerignore
├── .github/workflows/
│   ├── ci.yml                            # Ruff lint, 13-test pytest suite, wheel/sdist build & static asset check
│   └── release.yml                       # Tag-verified PyPI Trusted Publisher (OIDC) + PEP 740 attestation release
├── README.md
├── docs/
│   └── ARCHITECTURE.md
├── src/tabir/
│   ├── __init__.py                       # Package version (0.1.0)
│   ├── schema.py                         # Pydantic contracts for traces, audits, interventions, logit lens, patching, dictionary, router, geometry & ScopeBench
│   ├── sae.py                            # JumpReLUSAE loader (.safetensors / .npz), encoder/decoder, error-preserving splice
│   ├── subject.py                        # SubjectBackend ABC, HFGemmaSubject (PyTorch hooks + unembedding + rollouts), DeterministicMockSubject
│   ├── tracer.py                         # TraceEngine: token-level decomposition, CE-recovery audit, daftar tracking
│   ├── interventions.py                  # InterventionEngine: clamping, additive steering, scaling, zero/mean ablation, KL/JS divergence
│   ├── logit_lens.py                     # LogitLensEngine: layer-by-layer residual unembedding & baseline-vs-steered diffs
│   ├── patching.py                       # ActivationPatchingEngine: denoising/noising (layer, pos) sweeps & single-latent SAE patching
│   ├── embeddings.py                     # EmbeddingBackend ABC, EmbeddingGemma2Backend (256-d MRL), DeterministicMockEmbedder
│   ├── dictionary.py                     # FeatureDictionaryStore (LanceDB cosine index) + lightweight JSON feature label cache
│   ├── autointerp.py                     # AutoInterpEngine: corpus scanner, decoder logit-boost projector, Ollama & mock explainers
│   ├── router.py                         # FunctionGemmaRouter (270M flat-schema tools), RuleBasedMockRouter & validated LabDispatcher
│   ├── geometry.py                       # GeometryEngine: centered Linear CKA, steered CKA drift, Participation Ratio & SAE polysemanticity
│   ├── evals.py                          # ScopeBenchEngine: 4-axis causal faithfulness benchmark suite (IOI, Factual, Negation, Refusal)
│   ├── server.py                         # Thread-safe localhost FastAPI server (WorkstationState, hook_lock, 12 HTTP routes)
│   ├── static/
│   │   └── index.html                    # Zero-CDN split-pane interactive workstation UI (HTML/CSS/SVG/JS)
│   └── cli.py                            # Typer CLI: fetch-*, trace, reconstruct-audit, steer, ablate, logit-lens, patch, index-features, autointerp, search-features, ask, geometry, eval, serve
└── tests/
    ├── test_step1_trace_sae.py           # JumpReLU math, error-preserving splicing, tracing, and reconstruction audits
    ├── test_step2_causal_lab.py          # Steering, ablation, Logit Lens trajectories, and activation/feature patching
    ├── test_step3_dictionary_router.py   # Auto-interp, idempotent LanceDB search, label caching, and 6-tool router dispatch
    ├── test_step4_scopebench_geometry.py # Linear CKA invariances, Participation Ratio, steered drift, polysemanticity, and ScopeBench scorecards
    └── test_step5_server_ui.py           # Zero-CDN UI verification, REST API validation, and end-to-end workstation tests
```

## 2. Core Data Contracts (`src/tabir/schema.py`)

* **Step 1 Tracing & Audits:** `HookSite` (`resid_post`, `attn_out`, `mlp_out`), `SAECheckpointSpec`, `FeatureActivation`, `TokenFeatureSlice`, `TokenLogit`, `TraceBundle`, and `ReconstructionAuditReport`.

* **Step 2 Causal Interventions, Logit Lens & Patching:**
  * `InterventionKind` (`clamp`, `add`, `scale`, `ablate_zero`, `ablate_mean`), `FeatureEdit`, `InterventionSpec`, `TokenDelta`, and `InterventionReport`.
  * `LogitLensLayerEntry` and `LogitLensReport` (with optional paired `baseline_layers` when run under intervention).
  * `PatchCell`, `FeaturePatchResult`, and `PatchingGridReport`.

* **Step 3 Semantic Dictionary, Auto-Interp & Router:**
  * `FeatureExample`: Max-activating context snippet (`prompt`, `position`, `token_str`, `activation`, `context_snippet` with `<<token>>` highlighting).
  * `FeatureRecord`: Canonical indexed entry per SAE latent storing `label`, `description`, `confidence`, activation statistics, `top_tokens`, `top_promoted_tokens`, `top_examples`, `source`, and `to_search_text()`.
  * `FeatureSearchHit`, `AutoInterpReport`, and `RouterDispatchResult`.

* **Step 4 Representation Geometry & ScopeBench:**
  * `FeaturePolysemanticity`: Cross-domain activation summary per SAE latent (`dominant_domain`, `domain_entropy`, `activation_frequency`, `mean_coactivations`, `domain_means`).
  * `GeometryReport`: Layer-wise `layer_participation_ratios`, symmetric `layer_cka_matrix`, optional `steered_cka_by_layer`, `mean_domain_entropy`, and ranked `monosemantic_features` / `polysemantic_features`.
  * `ScopeBenchTask`: Minimal-pair task specification (`task_id`, `category` in `{"ioi", "factual_recall", "negation", "refusal_sycophancy"}`, `clean_prompt`, `corrupted_prompt`, `target_token`, `foil_token`, optional `candidate_features`).
  * `TaskFaithfulnessResult` and `ScopeBenchScorecard`: Full 4-axis quantitative scorecard with `.to_markdown()` and dual JSON/Markdown persistence under `tabir_workspace/evals/`.

## 3. JumpReLU SAE Engine (`src/tabir/sae.py`)

`JumpReLUSAE` implements the exact Gemma Scope 2 parameterization (`w_enc`, `b_enc`, `w_dec`, `b_dec`, `threshold`):

$$
z = x W_{\text{enc}} + b_{\text{enc}}
$$

$$
f(x) = \max(z, 0) \odot \mathbf{1}[z > \theta]
$$

$$
\hat{x} = f(x) W_{\text{dec}} + b_{\text{dec}}
$$

### Error-Preserving Activation Splicing

Naive SAE interventions replace $x$ directly with $\hat{x}_{\text{modified}}$, conflating the causal effect of editing latent $i$ with the SAE's residual reconstruction error $\varepsilon = x - \hat{x}$. `JumpReLUSAE.splice()` isolates the causal edit:

$$
x_{\text{intervened}} = \hat{x}_{\text{modified}} + (x - \hat{x}_{\text{original}})
$$

When `modified_acts == encode(x)`, $x_{\text{intervened}} = x$ identically. When latent $i$ is shifted by $\Delta a_i$, the residual delta equals:

$$
x_{\text{intervened}} - x = \Delta a_i W_{\text{dec}}[i]
$$

## 4. Subject Hook Harness (`src/tabir/subject.py`)

`SubjectBackend` exposes four core primitives implemented by both **`HFGemmaSubject`** (PyTorch) and **`DeterministicMockSubject`** (NumPy):

1. **`forward_with_cache(prompt, layers, site, hook_fn)`**: Registers forward hooks inside a `try ... finally` block (guaranteeing cleanup) to capture or modify intermediate activations at any layer/site.
2. **`project_to_logits(residual)`**: Applies the model's final `RMSNorm`, output unembedding matrix $W_U$, and Gemma 3 `final_logit_softcapping` ($\text{cap} \cdot \tanh(\ell / \text{cap})$ when configured) to decode intermediate residual vectors or SAE decoder rows into vocabulary logits.
3. **`encode_single_token(text)` / `decode_token(token_id)`**: Resolves target and foil tokens consistently across Logit Lens, Activation Patching, Auto-Interp, and ScopeBench.
4. **`generate_with_hook(prompt, max_new_tokens, layers, site, hook_fn)`**: Runs greedy autoregressive decoding with active causal hooks for side-by-side baseline vs. steered rollouts.

`HFGemmaSubject` resolves decoder layers and final `RMSNorm` across both text-only Gemma 3 checkpoints (`model.layers`, `model.norm`) and multimodal Gemma 3 checkpoints (`language_model.model.*` / `model.language_model.*`).

## 5. Causal Intervention Engines (Step 2)

### 5.1 Steering, Clamping & Ablation (`src/tabir/interventions.py`)

`build_sae_hook()` applies composable `FeatureEdit` lists to non-BOS positions (or explicit token indices) and splices the edited sparse vector back into the residual stream. `InterventionEngine` compares baseline and intervened next-token distributions via Kullback–Leibler and Jensen–Shannon divergence:

$$
D_{\text{KL}}(p \mathbin{\Vert} q) = \sum_v p_v \ln \frac{p_v}{q_v}
$$

$$
D_{\text{JS}}(p \mathbin{\Vert} q) = \frac{1}{2} D_{\text{KL}}(p \mathbin{\Vert} m) + \frac{1}{2} D_{\text{KL}}(q \mathbin{\Vert} m), \qquad m = \frac{p + q}{2}
$$

### 5.2 Logit Lens (`src/tabir/logit_lens.py`)

`LogitLensEngine` caches `resid_post` across all layers $\ell \in \lbrace 0, \dots, L - 1 \rbrace$, projects the selected token position through `project_to_logits()`, and computes top-$k$ predictions, target-token probability and 1-based rank, and predictive entropy:

$$
H\left(p^{(\ell)}\right) = -\sum_v p_v^{(\ell)} \ln p_v^{(\ell)}
$$

When given an `InterventionSpec`, it runs both clean and intervened trajectories so layer-by-layer divergence starts strictly at the hooked layer.

### 5.3 Activation & Single-Latent SAE Patching (`src/tabir/patching.py`)

Given a minimal pair `(clean_prompt, corrupted_prompt, target_token, foil_token)`, let $\Delta = \text{logit}(\text{target}) - \text{logit}(\text{foil})$ at the final token position. `ActivationPatchingEngine` sweeps every `(layer, position)` (right-aligned if tokenization lengths differ) and computes normalized recovery:

$$
\text{Recovery}_{\text{denoise}}(\ell, t) = \frac{\Delta_{\text{patched}}(\ell, t) - \Delta_{\text{corrupt}}}{\Delta_{\text{clean}} - \Delta_{\text{corrupt}}}
$$

$$
\text{Recovery}_{\text{noise}}(\ell, t) = \frac{\Delta_{\text{clean}} - \Delta_{\text{patched}}(\ell, t)}{\Delta_{\text{clean}} - \Delta_{\text{corrupt}}}
$$

When `--with-sae` is supplied, the engine additionally ranks candidate latents at `sae.spec.layer` by peak differential activation across token positions:

$$
\max_t \left\lvert f_{\text{clean}}(t, i) - f_{\text{corrupt}}(t, i) \right\rvert
$$

and patches each latent individually via `JumpReLUSAE.splice()` to isolate sparse causal features.

## 6. Semantic Feature Dictionary, Local Auto-Interp & Lab Router (Step 3)

### 6.1 Embedding Backends (`src/tabir/embeddings.py`)

* **`EmbeddingGemma2Backend`**: Loads a local EmbeddingGemma / EmbeddingGemma 2 checkpoint (`local_files_only=True`) via `SentenceTransformer(..., truncate_dim=dim)` (default $d = 256$ Matryoshka Representation Learning), applying asymmetric document (`title: none | text: ...`) and query (`task: search result | query: ...`) prefixes with $L_2$ normalization. The `[search]` extra installs `sentence-transformers[image]>=6.1.0` and `pillow` so multimodal EmbeddingGemma 2 checkpoints initialize `AutoProcessor` offline.
* **`DeterministicMockEmbedder`**: Zero-weight signed SHA-256 word + character 3-gram hashing into $\mathbb{R}^d$ for deterministic offline tests.

### 6.2 Semantic Feature Dictionary & Label Cache (`src/tabir/dictionary.py`)

* **`FeatureDictionaryStore`**: Lazily imports `lancedb` and `pyarrow` to manage an embedded local table (`feature_dictionary`) under `tabir_workspace/lancedb/` with idempotent `record_id = "{sae_id}:{feature_id}"` upserts, cosine prefiltered concept search, and `search_similar_feature()` neighbor lookup.
* **Lightweight Label Cache (`load_cached_labels` / `save_cached_labels`):** Persists `{feature_id: label}` mappings to `tabir_workspace/dictionary/<sae_id>_labels.json`, automatically merged into `sae.feature_labels` by `_load_subject_and_sae()` across all CLI and server workflows without opening LanceDB.

### 6.3 Corpus-Grounded Local Auto-Interp (`src/tabir/autointerp.py`)

`AutoInterpEngine` combines two mechanistic signals per latent: (1) max-activating non-BOS contexts from a local corpus (`DEFAULT_CORPUS_PROMPTS` or `--corpus-file`) and (2) decoder logit-boost tokens obtained by projecting $W_{\text{dec}}[i]$ through `subject.project_to_logits()`. `OllamaExplainer` constrains local loopback Ollama output (`temperature=0.0`) with Pydantic JSON Schema to emit `(label, description, confidence)`.

### 6.4 FunctionGemma Lab Router (`src/tabir/router.py`)

`FunctionGemmaRouter` (loopback Ollama `functiongemma`, `temperature=0.0`) and `RuleBasedMockRouter` map natural-language instructions onto six flat-parameter schemas (`trace_prompt`, `search_features`, `steer_feature`, `ablate_feature`, `run_logit_lens`, `run_activation_patch`). `LabDispatcher` validates bounds (`0 <= feature_id < sae.d_sae`, mode enums, result limits) before execution and logs every dispatch in `daftar`.

## 7. Representation Geometry & ScopeBench Suite (Step 4)

### 7.1 Representation Geometry (`src/tabir/geometry.py`)

`GeometryEngine` collects non-BOS residual representations across multi-domain prompts (`geography`, `sentiment`, `neuroscience`, `mathematics`, or custom domains) at every layer $\ell \in \lbrace 0, \dots, L - 1 \rbrace$ and computes three complementary diagnostics:

#### 1. Centered Linear CKA (`linear_cka`)

Given column-centered activation matrices $X_c \in \mathbb{R}^{N \times d_1}$ and $Y_c \in \mathbb{R}^{N \times d_2}$:

$$
\text{CKA}(X, Y) = \frac{\lVert Y_c^\top X_c \rVert_F^2}{\lVert X_c^\top X_c \rVert_F \cdot \lVert Y_c^\top Y_c \rVert_F} \in [0, 1]
$$

Computed via Gram matrices $K_X = X_c X_c^\top$ whenever $N \le \max(d_1, d_2)$ for fast execution on wide hidden dimensions. Centered Linear CKA is invariant to orthogonal rotations, isotropic scaling, and uniform constant translations (meaning uniform `ADD` steering cancels at the exact injection layer and reveals drift strictly downstream through attention/MLP/RMSNorm nonlinearities, whereas token-dependent `SCALE`, `CLAMP`, or `ABLATE_ZERO` interventions produce immediate drift at the hooked layer).

#### 2. Effective Dimensionality / Participation Ratio (`participation_ratio`)

From the covariance eigenvalues $\lambda_i = \sigma_i^2$ of $X_c$:

$$
\text{PR}(X) = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}
$$

This measures how many orthogonal directions actively carry variance at each layer.

#### 3. SAE Cross-Domain Polysemanticity (`compute_polysemanticity`)

For each active SAE latent $i$ with mean activation $\mu_{d,i}$ across $D$ domains:

$$
p_{d,i} = \frac{\mu_{d,i}}{\sum_{d'=1}^{D} \mu_{d',i}}, \qquad H_{\text{dom}}(i) = -\frac{1}{\ln D} \sum_{d=1}^{D} p_{d,i} \ln p_{d,i} \in [0, 1]
$$

Here $H_{\text{dom}} \to 0$ indicates domain-selective monosemanticity and $H_{\text{dom}} \to 1$ indicates cross-domain polysemanticity, paired with mean co-activation degree ($\mathbb{E}[L_0 - 1 \mid f_i > 0]$).

### 7.2 ScopeBench 4-Axis Causal Faithfulness Suite (`src/tabir/evals.py`)

`ScopeBenchEngine` benchmarks an SAE checkpoint across minimal pairs spanning four mechanistic task families (`ioi`, `factual_recall`, `negation`, `refusal_sycophancy`, or custom JSONL via `--suite-file`) plus unrelated control prompts. For each task, it selects the strongest causal latent $i^{\star}$ from the top differential candidate pool (or explicit `candidate_features`) and scores four orthogonal axes:

#### 1. Causal Necessity

Normalized logit-difference drop when zero-ablating $i^{\star}$ on the clean prompt via error-preserving splicing:

$$
\text{Necessity} = \frac{\Delta_{\text{clean}} - \Delta_{\text{ablated}}}{\Delta_{\text{clean}} - \Delta_{\text{corrupt}}}
$$

#### 2. Causal Sufficiency

Normalized logit-difference recovery when patching clean non-BOS activations of $i^{\star}$ onto the right-aligned corrupted prompt:

$$
\text{Sufficiency} = \frac{\Delta_{\text{steered}} - \Delta_{\text{corrupt}}}{\Delta_{\text{clean}} - \Delta_{\text{corrupt}}}
$$

#### 3. Selectivity (Collateral Damage Control)

Mean next-token KL divergence across unrelated control prompts when ablating $i^{\star}$, mapped into $(0, 1]$:

$$
\text{Selectivity} = \exp\left(-\overline{D}_{\text{KL}}\right)
$$

#### 4. Reconstruction Fidelity

Multi-prompt $L_0$, $R^2$, cosine similarity, and CE loss recovered across all unique benchmark prompts via `TraceEngine.audit_reconstruction()`, optionally paired with mean Participation Ratio and mean SAE domain entropy.

The aggregate **Composite Causal Faithfulness** score averages the clipped $[0, 1]$ values of Necessity, Sufficiency, Selectivity, and CE Loss Recovered, and writes both JSON and Markdown scorecards to `tabir_workspace/evals/`.

## 8. Localhost Workstation Server, Zero-CDN UI & Packaging (Step 5)

### 8.1 Thread-Safe FastAPI Server (`src/tabir/server.py`)

`create_app(state: WorkstationState)` wraps all Steps 1–4 engines behind typed Pydantic request models and a shared `threading.Lock` (`state.hook_lock`). Every endpoint that registers PyTorch forward hooks acquires `hook_lock`, preventing overlapping HTTP requests from corrupting residual-stream hook handles on shared subject weights.

| Method & Route | Backing Engine | Purpose |
| :--- | :--- | :--- |
| `GET /` | Static asset loader | Serves `src/tabir/static/index.html` |
| `GET /health` | `WorkstationState` | Liveness probe returning version, subject, and SAE ID |
| `GET /api/status` | `WorkstationState` | Model geometry, hook site, SAE spec, indexed feature count, router/embedder metadata |
| `POST /api/trace` | `TraceEngine` | Token-level sparse decomposition and next-token logits |
| `POST /api/intervene` | `InterventionEngine` | Error-preserving `add`, `clamp`, `scale`, `ablate_zero`, `ablate_mean` + greedy rollouts |
| `POST /api/logit-lens` | `LogitLensEngine` | Layer-wise unembedding trajectory with optional steered overlay |
| `POST /api/patch` | `ActivationPatchingEngine` | Denoising/noising `(layer, position)` recovery grid + single-latent SAE patches |
| `POST /api/search-features` | `FeatureDictionaryStore` | Semantic concept search over local LanceDB dictionary |
| `POST /api/ask` | `LabDispatcher` | Natural-language tool dispatch via FunctionGemma or mock router |
| `POST /api/geometry` | `GeometryEngine` | Participation Ratio, layer $\times$ layer Linear CKA, steered CKA drift, polysemanticity |
| `POST /api/eval` | `ScopeBenchEngine` | Full 4-axis ScopeBench audit with JSON/Markdown scorecard export |
| `GET /api/artifacts` | Workspace scanner | Lists most recent saved JSON bundles across all `tabir_workspace/` buckets |

### 8.2 Zero-CDN Split-Pane Interactive Workbench (`src/tabir/static/index.html`)

The UI is a single self-contained HTML/CSS/SVG/JS document with zero external `<script>`, `<link>`, font, or CDN references (verified automatically by `tests/test_step5_server_ui.py`):

* **Top Command Bar:** Runtime status pills and natural-language **FunctionGemma `ask`** dispatch bar.
* **Left Pane:** Clickable **Token Microscope** (shaded by per-token $L_0$ with one-click `Steer`/`Ablate` buttons per active latent), **Causal Steering & Ablation Deck** (mode selector, strength slider, rollout length, error-preserving toggle), and **Semantic Feature Dictionary** search panel.
* **Right Pane (5 Tabs):** **Intervention Diff** (KL/JS/CE cards, promoted/demoted bars, baseline vs. steered rollouts), **Logit Lens** (inline SVG probability trajectory across layers), **Activation Patching** (Layer $\times$ Token recovery heatmap + causal SAE latent ranking), **ScopeBench & Geometry** (4-axis scorecard, inline SVG Participation Ratio curve, CKA heatmap), and **Artifacts** browser.

### 8.3 Packaging, Containerization & CI/CD

* **Python Distribution:** `uv build` packages `src/tabir/static/index.html` inside both sdist and wheel distributions.
* **Docker (`Dockerfile`):** Installs `.[api,search,ollama]` on `python:3.12-slim` and exposes port `8765`, supporting offline execution by bind-mounting local `models/`, `saes/`, and `tabir_workspace/`.
* **CI & Trusted Publishing (`.github/workflows/`):** `ci.yml` runs Ruff linting, all 13 pytest suites, wheel/sdist builds, `twine check`, and bundled UI asset verification on every push and pull request; `release.yml` validates tag-to-`pyproject.toml` version parity and publishes signed wheels to PyPI via OIDC Trusted Publishing (`pypa/gh-action-pypi-publish@release/v1`).

## 9. Provenance & Workspace Layout

Every CLI command and Web UI experiment wraps execution in `daftar.track(...)` and persists self-contained artifacts alongside the embedded vector index:

```text
tabir_workspace/
├── traces/          # tabir.trace.prompt           -> trace-<hash>.json
├── audits/          # tabir.audit.reconstruction   -> audit-<hash>.json
├── interventions/   # tabir.intervention.run       -> int-<hash>.json
├── logit_lens/      # tabir.logit_lens.run         -> lens-<hash>.json
├── patching/        # tabir.patching.grid          -> patch-<hash>.json
├── autointerp/      # tabir.autointerp.run         -> autointerp-<hash>.json
├── dictionary/      # Cached JSON labels           -> <sae_id>_labels.json
├── lancedb/         # tabir.dictionary.upsert      -> feature_dictionary.lance/
├── geometry/        # tabir.geometry.analyze       -> geo-<hash>.json
└── evals/           # tabir.eval.scopebench        -> scopebench-<hash>.{json,md}
```

Router dispatches are recorded directly in `.daftar/` under `tabir.router.dispatch` linked to the downstream artifact IDs (`trace_id`, `intervention_id`, `lens_id`, `patch_id`).