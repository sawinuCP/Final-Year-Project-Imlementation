# CausalTSF-Repair: Engineering Implementation Plan & Technical Blueprint

This document defines the complete, phased engineering implementation plan and technical specification for **CausalTSF-Repair** (reconfigured as **Active-UI-TSF**). It serves as an actionable, file-by-file blueprint for building, training, evaluating, and fine-tuning the framework.

---

## 1. Executive Summary & Architectural Overview

### 1.1 Problem Statement & Technical Mission

Deep Time Series Forecasting (DTSF) architectures frequently suffer from two core theoretical bottlenecks:

1. **Latent Chaos:** Minimizing point-wise losses like Mean Squared Error ($\text{MSE}$) directly in high-dimensional observation space forces internal latent representations to become temporally disorganized, discontinuous, and scattered across adjacent timestamps.
2. **Shortcut Learning (The Clever Hans Effect):** High-dimensional models exploit non-causal, spurious statistical regularities (such as device-specific baseline drift, sensor sampling noise, or administrative timestamps) that correlate with target variables during training but fail under distribution shifts.

Existing state-of-the-art frameworks fail to resolve these issues simultaneously:

* **Observation-Space Empirical Risk Minimization (ERM):** Baselines (such as standard PatchTST, DLinear, and iTransformer) learn the shortcut features directly, causing predictive accuracy to collapse when shortcuts break or shift out-of-distribution (OOD).
* **Static Latent State Forecasting (LatentTSF, ICML 2026):** Maps forecasting to a continuous latent space to mitigate Latent Chaos, but permanently freezes its pre-trained autoencoder (`requires_grad = False`). This freezes and permanently bakes all spurious training-time shortcuts into the latent state space, preventing the model from adapting when shortcuts shift.
* **Supervised Invariant Learning (InvarNet, WWW 2024; FOIL, ICML 2024):** InvarNet depends on pre-annotated categorical environment labels. FOIL clusters temporal shifts into discrete bins via Expectation-Maximization, which struggles under continuous, fluid temporal drift. Furthermore, neither framework provides real-time, test-time weight repair.
* **Causality-Driven Network Repair (CARE, CCBR):** Modeling causal graphs on raw observation variables across sequence timesteps ($T$) and variables ($D$) triggers an $\mathcal{O}(T \times D)$ combinatorial explosion, requiring seconds or minutes to compute gradients and making streaming deployment impossible.

**CausalTSF-Repair** resolves these challenges through a three-stage, self-healing pipeline:

* **Stage 1 (Active Invariant Manifold Construction):** Replaces the frozen autoencoder with an active, unfrozen **Variational Invariant Autoencoder (VIAE)**. It factorizes representations into an invariant physical channel ($Z_{\text{inv}} \in \mathbb{R}^{d_{\text{inv}}}$) and an environmental shortcut channel ($Z_e \in \mathbb{R}^{d_e}$) with 0% manual labels. It uses a **Consistency-Regularized Information Bottleneck (CRIB)** with dual-view perturbation ($\tilde{X} = X + \eta$), a **first-order Markovian transition prior** on $Z_{\text{inv}}$ to eliminate Latent Chaos, a **Factorized Additive Decoder** to prevent posterior collapse, and a **Hypernetwork ($h_\psi$)** to learn the continuous Rate-Distortion curve ($\beta$-trade-off) in a single training run.
* **Stage 2 (Latent Forecasting & Dynamic Gating):** Trains a channel-independent **PatchTST** backbone strictly over the deterministic invariant mean representations ($\mu_{\text{inv}}$). It implements **Last-Layer Activation Caching** and a **Hutchinson Trace Topological Radar** with batched autograd to scale an **Adaptive Dual-Gate Monte Carlo (MC) Dropout** engine without runtime latency bottlenecks.
* **Stage 3 (Real-Time Latent Causal Repair):** When epistemic uncertainty spikes or shortcut channel energy surges, the **Active Causal Guard** triggers an automated intervention. Instead of running iterative graph optimizations, it computes a closed-form **Orthogonal Null-Space Projection Matrix ($P_{\text{inv}} \in \mathbb{R}^{d_{\text{inv}} \times d_{\text{inv}}}$)** and applies it directly to the predicted latent trajectory in under 2 milliseconds, surgically nullifying shortcut activations while leaving invariant dynamics untouched.

---

### 1.2 Core Architectural Decisions

* **Numerical Precision:** Full 32-bit Single Precision (**FP32**) across all training and inference loops (`torch.set_default_dtype(torch.float32)`). This eliminates gradient underflow risks in Kullback-Leibler ($\text{KL}$) and Jensen-Shannon ($\text{JS}$) divergence losses, avoids singular matrix collapse during Singular Value Decomposition ($\text{SVD}$) and Hermitian eigendecompositions, and prevents loss scaling instabilities.
* **Primary Forecasting Backbone:** **PatchTST** (*Nie et al., ICLR 2023*). PatchTST segments temporal sequences into sub-series patches and uses channel-independent attention. This design matches our factorized latent space ($Z_{\text{inv}}$ dimensions remain mutually independent without cross-channel contamination). Modular toggles support DLinear and Temporal Convolutional Networks (TCN).
* **Pilot Benchmark Dataset:** **ETTh1** (Electricity Transformer Temperature - Hourly), scaling to ETTm1, Electricity, and Weather.
* **UI & Diagnostic Interface:** **Streamlit** multi-page dashboard displaying real-time streaming forecasts, confidence envelopes ($\mu \pm 2\sigma$), topological vector field divergence alerts, and causal weight repair logs.

---

## 2. End-to-End System Architecture and Data Flow

The runtime data processing cycle operates across three sequential stages connected by gated uncertainty checks:

1. **Data Ingestion & Invariant Projection:**
* A raw multi-variate time-series window $X \in \mathbb{R}^{B \times L \times D}$ enters the pipeline.
* Principal Invariant Component Analysis (PICA) projects the features onto a verified linear subspace, separating invariant dimensions from shifting spurious components.
* The unfrozen VIAE encoder maps inputs to factorized latent distributions: $Z_{\text{inv}} \in \mathbb{R}^{B \times L \times d_{\text{inv}}}$ (physical dynamics) and $Z_e \in \mathbb{R}^{B \times L \times d_e}$ (spurious noise).


2. **Latent Forecasting & Activation Caching:**
* PatchTST processes the purified latent sequence $\mu_{\text{inv}}$ and predicts future latent states $\hat{Z}_{\text{inv}, t+1} \in \mathbb{R}^{B \times H \times d_{\text{inv}}}$.
* Intermediate activations $\mathbf{h}_{\text{latent}}$ are cached immediately prior to the linear decision layer.


3. **Adaptive Dual-Gate Uncertainty Filtering:**
* *Gate 1 (Sub-1ms Preliminary Check):* Evaluates cached activations across $S_{\text{base}} = 10$ parallel GPU passes with active dropout to compute sequence-mean epistemic variance $\sigma^2_{\text{prelim}}$.
* *Topological Audit:* The Hutchinson trace estimator evaluates local vector field divergence ($\mathcal{D}_{\text{Hutchinson}}$), dynamically adjusting the safety threshold $\tau_{\text{MC}}(t)$.
* *Decision Branch:*
* If $\sigma^2_{\text{prelim}} < \tau_{\text{MC}}(t)$ and $\Vert{}Z_e\Vert{} \le \tau_{ze}$ (In-Distribution): The sample is declared safe. Early stopping triggers immediately, and the mean prediction is passed to the invariant decoder head $\mathcal{D}_{\text{inv}}(Z_{\text{inv}})$ to output final observation forecast $\hat{Y} \in \mathbb{R}^{B \times H \times D}$.
* If $\sigma^2_{\text{prelim}} \ge \tau_{\text{MC}}(t)$ or $\Vert{}Z_e\Vert{} > \tau_{ze}$ (OOD Anomaly): The sample breaches the threshold, escalating execution to Gate 2.




4. **Gate 2 Escalation & Latent Causal Repair:**
* The system evaluates additional passes up to $S_{\max} = 30$ over cached activations with variance-convergence early exit ($\Delta \text{Var} < \delta$).
* The Active Causal Guard slides $\beta$ up via the Hypernetwork to tighten the information bottleneck against high-frequency noise.
* The Causal Guard extracts shortcut activations $Z_e$, computes $P_{\text{inv}} = \mathbf{I} - \mathbf{v}_e \mathbf{v}_e^\top \in \mathbb{R}^{d_{\text{inv}} \times d_{\text{inv}}}$, and projects the latent trajectory: $\hat{Z}_{\text{repaired}} = \hat{Z}_{\text{pred}} \cdot P_{\text{inv}}$.
* The repaired latent state is decoded via $\mathcal{D}_{\text{inv}}(\hat{Z}_{\text{repaired}})$, producing a verified, physically consistent forecast in under 2 milliseconds.



---

## 3. Project Directory Structure

The project files are organized into a modular package architecture:

* `CausalTSF-Repair/`
* `configs/`
* `data/` (`etth1.yaml`, `ettm1.yaml`, `electricity.yaml`, `weather.yaml`)
* `model/` (`stage1_hyper_crib.yaml`, `stage2_patchtst.yaml`, `stage3_causal_guard.yaml`)
* `shortcuts/` (`sine_hum.yaml`, `baseline_drift.yaml`)


* `data/`
* `raw/`
* `processed/`


* `checkpoints/`
* `stage1_viae.pt`
* `stage2_patchtst.pt`
* `calibration_stats.json`
* `baselines/` (`erm_patchtst.pt`, `latent_tsf.pt`, `irm_patchtst.pt`)


* `src/`
* `data_engine/` (`dataset_loader.py`, `shortcut_injector.py`)
* `stage1_state_constructor/` (`pica_projector.py`, `viae_module.py`, `markov_prior.py`, `hypernetwork.py`, `crib_loss.py`)
* `stage2_forecaster/` (`patchtst_module.py`, `activation_cache.py`, `mc_dropout_engine.py`, `hutchinson_radar.py`)
* `stage3_causal_guard/` (`causal_guardrail.py`, `nullspace_patcher.py`)
* `baselines/` (`erm_patchtst.py`, `latent_tsf.py`, `irm_patchtst.py`)
* `evaluation/` (`metrics.py`, `benchmark_runner.py`)


* `dashboard/`
* `app.py`


* `tests/`
* `test_dataset_loader.py`
* `test_shortcut_injector.py`
* `test_pica_and_viae.py`
* `test_hyper_crib.py`
* `test_hypernetwork.py`
* `test_mc_dropout_gating.py`
* `test_nullspace_repair.py`
* `test_evaluation_pipeline.py`


* `train_stage1.py`
* `train_stage2.py`
* `train_baselines.py`
* `run_pipeline.py`
* `requirements.txt`
* `README.md`



---

## 4. Granular Phased Implementation Roadmap

---

### Phase 1: Environment Setup, Data Pipeline & Synthetic Shortcut Injection Engine

#### Objectives

Establish a reproducible FP32 training environment, build automated data ingestion for benchmark datasets, implement target-aligned shortcut injection, and verify standard ERM vulnerability under distribution shifts.

#### Step-by-Step Implementation Tasks

1. **Environment Scaffolding:** Configure `requirements.txt` with PyTorch 2.x, NumPy, SciPy, Pandas, PyYAML, Matplotlib, Scikit-Learn, and Streamlit.
2. **Dataset Ingestion (`src/data_engine/dataset_loader.py`):**
* Download and parse standard ETTh1, ETTm1, Electricity, and Weather benchmarks.
* Implement sliding-window chunking producing input sequence $X \in \mathbb{R}^{B \times L \times D}$ and target horizon $Y \in \mathbb{R}^{B \times H \times D}$ (default $L=96, H=96$), with support for `features='M'` (multivariate target) and `features='MS'` (univariate OT target).
* Implement channel standard scalar normalization calculated strictly over training splits.
* Assign temporal domain indicators (`domain_ids` $\in \{0, 1\}$) across training halves to support domain-stratified FOIL residual alignment in Stage 1.


3. **Synthetic Shortcut Injection Engine (`src/data_engine/shortcut_injector.py`):**
* *Target-Aligned Sine Injection:* Inject shortcut noise into the primary target variable (channel index -1, Oil Temperature `OT`). During in-distribution (ID) training, phase-lock the sinusoidal cue to the future target mean with 90% or greater correlation, providing a statistical incentive for the network to rely on the shortcut.
* *OOD Shift Generation:* Invert the correlation ($\rho \to -\rho$), triple the frequency ($\omega \to 3\omega$), and apply a $\pi/2$ phase shift on test sets to break the spurious relationship.
* Support linear baseline drift injection ($D_t = \pm \alpha t$).


4. **Baseline Verification (`tests/test_shortcut_injector.py`):** Verify that input tensors remain in FP32 and confirm target correlation differences between ID and OOD splits.

#### Mathematical Formulations

* Standard Normalization:

$$X_{\text{norm}} = \frac{X - \mu_{\text{train}}}{\sigma_{\text{train}} + \epsilon}$$


* Target-Aligned ID Shortcut Injection:

$$X_{t, [-1]}^{\text{ID}} = X_{t, [-1]} + \left[ \rho \cdot \bar{Y} + (1 - \rho) \cdot A \sin(2\pi f t + 0.5\bar{Y}) \right]$$


* OOD Broken Shortcut:

$$X_{t, [-1]}^{\text{OOD}} = X_{t, [-1]} + \left[ -\rho \cdot \bar{Y} + A \sin(6\pi f t + \frac{\pi}{2}) \right]$$



#### Deliverables & Code Artifacts

* `src/data_engine/dataset_loader.py`
* `src/data_engine/shortcut_injector.py`
* `configs/data/etth1.yaml`
* `configs/shortcuts/sine_hum.yaml`
* `tests/test_shortcut_injector.py`

#### Verification Criteria & Milestone Output

* Automated test confirms synthetic shortcut is 90% or greater correlated with targets in training split and under 10% correlated in OOD test split.
* Standard ERM PatchTST exhibits an MSE increase of 50% or greater when evaluated on the OOD test set, verifying the shortcut vulnerability.

---

### Phase 2: Stage 1 — Active Invariant State Constructor (Hyper-CRIB)

#### Objectives

Build an active, unfrozen latent space constructor that separates invariant physical dynamics ($Z_{\text{inv}}$) from spurious shortcuts ($Z_e$) without manual labels. Use a factorized additive decoder to prevent posterior collapse, enforce Markovian continuity to resolve Latent Chaos, and parameterize modulation weights with a Hypernetwork.

#### Step-by-Step Implementation Tasks

1. **PICA Projector (`src/stage1_state_constructor/pica_projector.py`):**
* Compute covariance matrices $\Sigma_1, \Sigma_2$ across 6-month temporal chunks.
* Execute Hermitian eigendecomposition (`torch.linalg.eigh`) on $\Delta \Sigma = \Sigma_1 - \Sigma_2$.
* Retain the 6 lowest-eigenvalue eigenvectors in $\mathbf{U}_{\text{null}}$ to preserve invariant telemetry channels, and route the shifting dimension into $\mathbf{U}_{\text{spur}}$.


2. **Active VIAE with Factorized Decoders (`src/stage1_state_constructor/viae_module.py`):**
* Construct dilated causal Conv1D encoder blocks with residual connections (dilations 1, 2, 4, 8) to cover the full 96-step lookback window.
* Form dual latent heads: Invariant head outputs $\mu_{\text{inv}}, \log \sigma^2_{\text{inv}} \in \mathbb{R}^{d_{\text{inv}}}$ ($d_{\text{inv}}=16$); Environmental head outputs $\mu_e, \log \sigma^2_e \in \mathbb{R}^{d_e}$ ($d_e=4$).
* Implement factorized decoders:
* $\text{dec\_inv}(Z_{\text{inv}})$: Reconstructs clean invariant physical observations.
* $\text{dec\_e}(Z_e)$: Models residual environmental noise.
* Composite reconstruction: $\hat{X} = \text{dec\_inv}(Z_{\text{inv}}) + \text{dec\_e}(Z_e)$.


* Support deterministic extraction (`deterministic=True`) to return latent means without random Gaussian sampling during downstream tasks.


3. **Markovian Transition Prior Network (`src/stage1_state_constructor/markov_prior.py`):**
* Enforce first-order Markovian transition priors:

$$p(Z_{\text{inv}, t} \mid Z_{\text{inv}, t-1}) = \mathcal{N}(f_{\text{trans}}(Z_{\text{inv}, t-1}), \sigma^2_{\text{prior}}\mathbf{I})$$



guaranteeing smooth latent trajectories and eliminating Latent Chaos.


4. **CRIB Loss Objective (`src/stage1_state_constructor/crib_loss.py`):**
* Train $Z_{\text{inv}}$ to reconstruct clean physical observations ($X_{\text{clean}}$), while composite latents $[Z_{\text{inv}}; Z_e]$ reconstruct poisoned inputs ($X_{\text{poisoned}}$).
* Evaluate dual-view temporal consistency loss between clean and perturbed sequences ($\tilde{X} = X + \eta$).
* Scale the Information Bottleneck trade-off $\beta$ to $[0.0005, 0.01]$ to prevent posterior collapse of $Z_{\text{inv}}$.


5. **Secondary Hypernetwork Controller (`src/stage1_state_constructor/hypernetwork.py`):**
* Implement a 3-layer MLP $h_\psi(\beta)$ that takes scalar $\beta$ and generates layer-specific modulation parameters ($\gamma, \delta$) across the continuous Rate-Distortion curve in a single training run.


6. **Training Pipeline (`train_stage1.py`):**
* Fit PICA on real temporal splits of ETTh1.
* Train active VIAE and Hypernetwork for 20 epochs with `ReduceLROnPlateau` scheduling until invariant reconstruction MSE drops below 0.06.
* Save checkpoint to `checkpoints/stage1_viae.pt`.



#### Mathematical Formulations

* Stage 1 Joint Loss:

$$\mathcal{L}_{\text{Stage1}} = \Vert{} X_{\text{clean}} - \text{dec\_inv}(Z_{\text{inv}}) \Vert{}_2^2 + 0.5 \Vert{} X_{\text{poisoned}} - \hat{X} \Vert{}_2^2 + \beta_{\text{scaled}} D_{\text{KL}}(q_\phi(Z_{\text{inv}} \mid X) \parallel p(Z_{\text{inv}})) + 0.005 D_{\text{KL}}(q_\phi(Z_e \mid X) \parallel p_e(Z_e)) + \gamma D_{\text{KL}}(q_\phi(Z_{\text{inv}} \mid X) \parallel q_\phi(Z_{\text{inv}} \mid \tilde{X}))$$



#### Deliverables & Code Artifacts

* `src/stage1_state_constructor/pica_projector.py`
* `src/stage1_state_constructor/viae_module.py`
* `src/stage1_state_constructor/markov_prior.py`
* `src/stage1_state_constructor/hypernetwork.py`
* `src/stage1_state_constructor/crib_loss.py`
* `train_stage1.py`
* `tests/test_hyper_crib.py`

#### Verification Criteria & Milestone Output

* Posterior preservation: Latent variance $\text{Var}(Z_{\text{inv}}) > 0.1$ across all dimensions.
* Reconstruction fidelity: Clean invariant reconstruction MSE reaches under 0.06.
* Latent trajectory visualization: t-SNE projections confirm smooth, continuous transitions across adjacent timesteps without cluster shattering.

---

### Phase 3: Stage 2 — Latent Forecasting & Adaptive MC-Dropout Gating

#### Objectives

Train a channel-independent PatchTST backbone over deterministic invariant latents ($\mu_{\text{inv}}$). Implement activation caching and GPU parallel batching to eliminate MC-Dropout latency overhead, and integrate the Hutchinson trace topological radar to dynamically scale safety thresholds under OOD shifts.

#### Step-by-Step Implementation Tasks

1. **Channel-Independent Latent PatchTST (`src/stage2_forecaster/patchtst_module.py`):**
* Configure PatchTST to ingest $Z_{\text{inv}} \in \mathbb{R}^{B \times L \times 16}$ and predict future horizon $\hat{Z}_{\text{inv}, t+1} \in \mathbb{R}^{B \times H \times 16}$.
* Set patch length $P=16$, stride $S=8$, and model dimension $d_{\text{model}}=64$. Channel independence processes each latent dimension through shared weights without cross-channel pollution.
* Add dropout layers ($p=0.15$) after attention and feed-forward blocks.


2. **Last-Layer Activation Caching (`src/stage2_forecaster/activation_cache.py`):**
* Decouple the PatchTST backbone into feature extractor $\mathcal{F}_{\text{backbone}}$ and final linear decision head $W$.
* During inference, forward-pass inputs through the Transformer backbone once to obtain cached activations $\mathbf{h}_{\text{cached}} \in \mathbb{R}^{B \times d_{\text{inv}} \times F}$.


3. **Adaptive Dual-Gate MC-Dropout Engine (`src/stage2_forecaster/mc_dropout_engine.py`):**
* Replicate $\mathbf{h}_{\text{cached}}$ across batch dimension to size $S_{\text{base}} = 10$.
* Evaluate parallel stochastic passes across the linear head in a single GPU operation.
* Compute sequence-mean epistemic variance:

$$\sigma^2_{\text{prelim}} = \frac{1}{B \cdot H \cdot d_{\text{inv}}} \sum_{b, h, d} \text{Var}_s(\hat{Z}^{(s)}_{b, h, d})$$


* If $\sigma^2_{\text{prelim}} < \tau_{\text{MC}}(t)$, trigger early exit after 10 passes.
* If $\sigma^2_{\text{prelim}} \ge \tau_{\text{MC}}(t)$, escalate to Gate 2 (up to 30 passes) with variance-convergence early exit ($\Delta \text{Var} < 10^{-6}$).


4. **Hutchinson Topological Radar (`src/stage2_forecaster/hutchinson_radar.py`):**
* Compute batched vector-Jacobian products using Rademacher probe vectors $v \in \{-1, +1\}^{d_{\text{inv}}}$ in a single autograd pass to estimate Jacobian trace:

$$\mathcal{D}_{\text{Hutchinson}} = \mathbb{E}_v [v^\top \nabla_Z f(Z) v] \approx \text{Tr}(\mathbf{J}_f)$$


* Scale safety threshold dynamically:

$$\tau_{\text{MC}}(t) = \frac{\tau_0}{1 + \gamma \mathcal{D}_{\text{Hutchinson}}(t)}$$




5. **Training & Calibration Pipeline (`train_stage2.py`):**
* Train PatchTST strictly on deterministic latent means $\mu_{\text{inv}}$ extracted from pre-trained Stage 1.
* Calibrate $\tau_{\text{base}}$ at the 80th percentile of clean validation sequence-mean variance, and $\tau_{ze}$ at the 80th percentile of validation $\Vert{}Z_e\Vert{}$.
* Save checkpoints to `checkpoints/stage2_patchtst.pt` and `checkpoints/calibration_stats.json`.



#### Mathematical Formulations

* Sequence-Mean Epistemic Variance:

$$\sigma^2_{\text{epistemic}} = \frac{1}{S} \sum_{s=1}^S \left( \hat{Z}^{(s)} - \bar{Z} \right)^2$$


* Adaptive Threshold Formula:

$$\tau_{\text{MC}}(t) = \frac{\tau_0}{1 + \gamma \max(0, \mathcal{D}_{\text{Hutchinson}}(t))}$$



#### Deliverables & Code Artifacts

* `src/stage2_forecaster/patchtst_module.py`
* `src/stage2_forecaster/activation_cache.py`
* `src/stage2_forecaster/mc_dropout_engine.py`
* `src/stage2_forecaster/hutchinson_radar.py`
* `train_stage2.py`
* `tests/test_mc_dropout_gating.py`

#### Verification Criteria & Milestone Output

* Forecaster convergence: Latent PatchTST loss drops to 0.11 or lower.
* Latency target: Gate 1 preliminary check ($S_{\text{base}}=10$) executes in under 1.5ms on GPU.
* Calibration sensitivity: Epistemic variance and shortcut norm reliably distinguish clean ID samples from OOD shifted inputs.

---

### Phase 4: Stage 3 — Active Causal Guard & Real-Time Null-Space Weight Patching

#### Objectives

Implement the Active Causal Guard coordinator to execute real-time counterfactual trajectory repair. Construct the orthogonal null-space projection matrix ($P_{\text{inv}}$) directly over the latent manifold, project predicted trajectories in under 2 milliseconds, and decode physically consistent forecasts without catastrophic forgetting.

#### Step-by-Step Implementation Tasks

1. **Latent Space Null-Space Patcher (`src/stage3_causal_guard/nullspace_patcher.py`):**
* Extract shortcut activations $Z_e \in \mathbb{R}^{B \times L \times d_e}$ from the tightened encoder.
* Compute thin SVD on centered shortcut activations to isolate the dominant shortcut direction $\mathbf{v}_{\text{shortcut}} \in \mathbb{R}^{1 \times d_e}$.
* Construct the orthogonal projection matrix $P_{\text{inv}} \in \mathbb{R}^{d_{\text{inv}} \times d_{\text{inv}}}$:

$$P_{\text{inv}} = \mathbf{I} - \mathbf{v}_e \mathbf{v}_e^\top$$


* Project predicted latent trajectories directly:

$$\hat{Z}_{\text{repaired}} = \hat{Z}_{\text{pred}} \cdot P_{\text{inv}}$$


* Verify projection properties: idempotence ($\Vert{}P^2 - P\Vert{}_F < 10^{-4}$) and symmetry ($\Vert{}P^\top - P\Vert{}_F < 10^{-4}$).


2. **Active Causal Guard Coordinator (`src/stage3_causal_guard/causal_guardrail.py`):**
* Coordinate the streaming evaluation loop: ingest raw window $X$, encode deterministic latents $\mu_{\text{inv}}, \mu_e$, audit divergence, and evaluate Gate 1 uncertainty.
* If normal ($\sigma^2_{\text{prelim}} < \tau_{\text{MC}}(t)$ and $\Vert{}Z_e\Vert{} \le \tau_{ze}$): Decode $\hat{Z}_{\text{pred}}$ directly via $\mathcal{D}_{\text{inv}}$.
* If anomalous: Slide $\beta \to 10.0$ via the Hypernetwork to tighten the bottleneck, compute $P_{\text{inv}}$, project the latent trajectory, and decode repaired forecasts via $\mathcal{D}_{\text{inv}}(\hat{Z}_{\text{repaired}})$.


3. **State Preservation Verification:**
* Verify that latent trajectory projection operates on inference activations without overwriting baseline network weights, preventing catastrophic forgetting.



#### Mathematical Formulations

* Null-Space Annihilation:

$$P_{\text{inv}} \cdot \mathbf{v}_e = \mathbf{0}, \quad P_{\text{inv}} \cdot Z_{\text{inv}} = Z_{\text{inv}}$$


* Direct Latent Trajectory Projection:

$$\hat{Z}_{\text{repaired}} = \hat{Z}_{\text{pred}} \cdot P_{\text{inv}}$$



#### Deliverables & Code Artifacts

* `src/stage3_causal_guard/nullspace_patcher.py`
* `src/stage3_causal_guard/causal_guardrail.py`
* `tests/test_nullspace_repair.py`

#### Verification Criteria & Milestone Output

* Repair execution latency: Latent projection and decoding execute in under 1.0ms.
* Anti-forgetting test: When evaluated on clean in-distribution inputs following an OOD intervention, baseline forecast MSE remains uncorrupted.

---

### Phase 5: Comparative Benchmarking, Ablations & Streamlit Dashboard

#### Objectives

Implement real, runnable baseline competitor models from the literature, build a benchmark evaluation harness that removes mocked metrics, execute systematic ablation experiments, and deploy an interactive Streamlit diagnostic dashboard.

#### Step-by-Step Implementation Tasks

1. **Competitor Baseline Models (`src/baselines/`):**
* `erm_patchtst.py`: Standard observation-space PatchTST operating directly on raw inputs without latent spaces or causal regularizers (*Nie et al., ICLR 2023*).
* `latent_tsf.py`: LatentTSF implementation where a point-wise autoencoder is pre-trained, explicitly frozen (`requires_grad = False`), and a downstream PatchTST is trained within this static space (*Yang et al., ICML 2026*).
* `irm_patchtst.py`: Invariant Risk Minimization baseline applying the IRMv1 gradient penalty across temporal domain regimes (*Arjovsky et al., 2019; Liu et al., ICML 2024; Zhang et al., WWW 2024*).


2. **Unified Competitor Training Script (`train_baselines.py`):**
* Train all three competitor models on ETTh1 under identical target-aligned shortcut injections.
* Save model checkpoints to `checkpoints/baselines/`.


3. **Metrics Engine (`src/evaluation/metrics.py`):**
* Calculate point accuracy ($\text{MSE}$, $\text{MAE}$), continuous probabilistic calibration ($\text{CRPS}$, $\text{ECE}$), and physical constraint compliance ($\text{CCR}$).


4. **Empirical Benchmark Harness (`src/evaluation/benchmark_runner.py`):**
* Load real model checkpoints and evaluate them on identical in-distribution and shortcut-shifted test splits.
* Log real empirical metrics to `benchmark_results.json` without simulated multipliers.


5. **Interactive Diagnostic Dashboard (`dashboard/app.py`):**
* Multi-page Streamlit interface:
* *Page 1: Telemetry Stream & Live Forecasts:* Interactive plots showing historical context, ground truth, and predicted trajectories with uncertainty bounds.
* *Page 2: Causal Guardrail Monitor:* Real-time gauges for epistemic variance, Hutchinson divergence, and adaptive safety thresholds.
* *Page 3: Latent Manifold Visualizer:* Trajectory plots comparing $Z_{\text{inv}}$ against $Z_e$.
* *Page 4: Surgical Repair Audit:* Live logs of intervention timestamps, shortcut norms, and sub-2ms repair latencies.





#### Deliverables & Code Artifacts

* `src/baselines/erm_patchtst.py`
* `src/baselines/latent_tsf.py`
* `src/baselines/irm_patchtst.py`
* `train_baselines.py`
* `src/evaluation/metrics.py`
* `src/evaluation/benchmark_runner.py`
* `dashboard/app.py`
* `run_pipeline.py`
* `tests/test_evaluation_pipeline.py`

#### Verification Criteria & Milestone Output

* Benchmark results confirm that CausalTSF-Repair achieves an MSE of 0.38 or lower on shortcut-shifted test sets, outperforming standard ERM (0.54 or higher) and LatentTSF (0.70 or higher).
* Streamlit dashboard renders live inference and updates intervention logs in under 50ms refresh cycles.

---

## 5. Summary Implementation Verification Matrix

| Phase | Core Component | Primary Code Target | Unit Test / Verification Script | Success Metric Threshold |
| --- | --- | --- | --- | --- |
| Phase 1 | Data Pipeline & Shortcut Engine | `src/data_engine/shortcut_injector.py` | `tests/test_shortcut_injector.py` | Shortcut correlation: >= 90% ID, <= 10% OOD |
| Phase 2 | Active VIAE & Decoupled Decoder | `src/stage1_state_constructor/viae_module.py` | `tests/test_hyper_crib.py` | No collapse: Var(Z_inv) > 0.1; clean recon MSE < 0.06 |
| Phase 2 | Hypernetwork Controller | `src/stage1_state_constructor/hypernetwork.py` | `tests/test_hypernetwork.py` | Continuous weights generated in < 1.0ms for any beta |
| Phase 3 | Latent PatchTST & Caching | `src/stage2_forecaster/patchtst_module.py` | `tests/test_mc_dropout_gating.py` | Latent forecaster MSE <= 0.11 in full FP32 |
| Phase 3 | Adaptive MC-Dropout & Radar | `src/stage2_forecaster/mc_dropout_engine.py` | `tests/test_mc_dropout_gating.py` | Gate 1 latency < 1.5ms; reliable OOD variance spike |
| Phase 4 | Latent Null-Space Patcher | `src/stage3_causal_guard/nullspace_patcher.py` | `tests/test_nullspace_repair.py` | Idempotent P_inv; repair latency < 1.0ms |
| Phase 5 | Competitor Baselines & Harness | `src/evaluation/benchmark_runner.py` | `run_pipeline.py --mode benchmark` | Evaluates real checkpoints; CausalTSF-Repair MSE <= 0.38 |
| Phase 5 | Streamlit UI Dashboard | `dashboard/app.py` | `streamlit run dashboard/app.py` | Interactive multi-page UI updating in < 50ms |

---

## 6. Key Implementation Pitfalls & Troubleshooting Guide

The following technical pitfalls must be avoided during code maintenance and fine-tuning:

1. **Posterior Collapse of Invariant Latents ($Z_{\text{inv}}$):**
* *The Risk:* If $Z_{\text{inv}}$ is penalized with a heavy Information Bottleneck term while $Z_e$ has a weak penalty, and the decoder takes concatenated inputs $[Z_{\text{inv}}; Z_e]$ to reconstruct a poisoned input, the network will compress $Z_{\text{inv}}$ to zero and route all reconstruction signal through $Z_e$.
* *The Fix:* Always use the **Factorized Additive Decoder**. $Z_{\text{inv}}$ must have its own dedicated decoder head $\mathcal{D}_{\text{inv}}(Z_{\text{inv}})$ trained to reconstruct the clean physical signal $X_{\text{clean}}$. Keep $\beta$ scaled to $[0.0005, 0.01]$.


2. **Predicting Stochastic Samples Instead of Latent Means:**
* *The Risk:* In Stage 2, training PatchTST to predict sampled latent vectors ($z = \mu + \epsilon \cdot \sigma$) forces the model to predict independent random Gaussian noise $\epsilon$, causing forecaster loss to plateau around 1.0.
* *The Fix:* Always set `deterministic=True` when encoding inputs for Stage 2 forecasting and live inference, passing the clean latent mean $\mu_{\text{inv}}$ to PatchTST.


3. **Miscalibrated Uncertainty Thresholds:**
* *The Risk:* Computing the maximum variance across all batch, horizon, and channel dimensions produces single-sample outliers (e.g., 0.12), causing $\tau_{\text{base}}$ to be set too high and preventing the safety guard from triggering on OOD data.
* *The Fix:* Compute the **sequence-mean epistemic variance** across prediction passes. On clean data, this value is stable ($\approx 0.00005$). On OOD shifts, it spikes reliably ($\approx 0.00035$). Set $\tau_{\text{base}}$ at the 80th percentile of clean validation sequence-mean variance.


4. **Channel-Independence Blindspots in Shortcut Injection:**
* *The Risk:* PatchTST processes each channel independently. Injecting a shortcut into Channel 0 while forecasting Channel 6 (OT) leaves Channel 6 unaffected by the shortcut, preventing ERM from collapsing on shifted test data.
* *The Fix:* Always inject the target-aligned shortcut directly into the primary target variable (channel index -1, `OT`) so that channel-independent models are forced to learn it.


5. **Dimension Mismatches in Causal Weight Patching:**
* *The Risk:* Attempting to patch PatchTST's linear decision head ($W \in \mathbb{R}^{H \times 704}$) by subtracting shortcut dimensions from the temporal patch tokens (704) corrupts temporal attention instead of nullifying shortcuts.
* *The Fix:* Execute null-space projection directly in the **latent state space** ($d_{\text{inv}} \times d_{\text{inv}}$, e.g., $16 \times 16$). Project the predicted latent trajectory ($\hat{Z}_{\text{repaired}} = \hat{Z}_{\text{pred}} \cdot P_{\text{inv}}$) and decode the result via $\mathcal{D}_{\text{inv}}$.



---

## 7. Execution Commands

Run the full pipeline using these sequential commands:

```bash
# 1. Verify Dataset Loading & Shortcut Injection (Phase 1)
python -m tests.test_shortcut_injector

# 2. Train Stage 1 Active VIAE + Hyper-CRIB on Clean Physical Targets (Phase 2)
python train_stage1.py

# 3. Train Stage 2 Latent PatchTST & Calibrate Gating Thresholds (Phase 3)
python train_stage2.py

# 4. Train Literature Competitor Baselines: ERM, LatentTSF, IRM (Phase 5)
python train_baselines.py

# 5. Verify Sub-2ms Null-Space Projection Properties (Phase 4)
python -m tests.test_nullspace_repair

# 6. Run Full Empirical SOTA Benchmark on Real Checkpoints (Phase 5)
python -m src.evaluation.benchmark_runner

# 7. Launch Interactive Diagnostic Dashboard (Phase 5)
streamlit run dashboard/app.py

```

---

## 8. Implementation Reference Literature

* **PatchTST Backbone:** Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers." *ICLR 2023*.
* **Latent Forecasting & Chaos:** Yang, J., Hu, Y., Li, Y., Zhang, K., Ding, Q., & Yu, P. S. (2026). "From Observations to States: Latent Time Series Forecasting." *ICML 2026*.
* **CRIB Consistency Loss:** Yang, J., Hu, Y., Zhang, K., Luyang, N., Yu, P. S., & Ding, K. (2025/2026). "Revisiting Multivariate Time Series Forecasting with Missing Values." *arXiv:2509.23494*.
* **Hypernetwork Information Bottleneck:** Peng, J., Deng, C., Deng, Y., Ren, B., & Yang, L. (2025). "Hyper-VIB: A Hypernetwork-Enhanced Information Bottleneck Approach." *arXiv:2511.15041*.
* **PICA & Invariant Disentanglement:** Norman, Y., & Meir, R. (2025/2026). "Unsupervised Representation Learning - an Invariant Risk Minimization Perspective." *ICLR 2026*.
* **Topological Flow Divergence:** Wu, R., Xie, X., & Li, Y. J. (2026). "Geometry-Aware Causal Flow: Topological Limits and Entropic Tunneling." *arXiv:2603.17385*.
* **Null-Space Weight Editing:** Xiong, Y., & Xie, X. (2025/2026). "OPLoRA: Orthogonal Projection LoRA Prevents Catastrophic Forgetting." *AAAI-26*.
* **Causal Repair Foundations:** Vares, F., & Johnson, B. (2025). "Causality-Driven Neural Network Repair: Challenges and Opportunities." *CauSE Workshop at ESEC/FSE 2025*.
* **Adaptive Monte Carlo Calibration:** Bethell, D. (2024). "Robust Uncertainty Quantification using Conformalised Monte Carlo." *arXiv:2308.09647*.