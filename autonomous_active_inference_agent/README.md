# The Unrestricted Active Inference Entity (10-Path Architecture)

[![Compute: Modal Serverless](https://img.shields.io/badge/Compute-Modal_Cloud-4f46e5.svg)](https://modal.com)
[![Reasoning: 10--Path Active Inference](https://img.shields.io/badge/Reasoning-POMDP_%2B_EFE-10b981.svg)](https://github.com/infer-actively/pymdp)
[![Plasticity: Fast Weight Programmer](https://img.shields.io/badge/Plasticity-FWP_%2B_Dynamic_MoE-f59e0b.svg)](https://arxiv.org/abs/2102.11174)
[![Memory: GitHub Filesystem](https://img.shields.io/badge/Memory-GitHub_Continuous_State-24292e.svg)](https://github.com)
[![Interface: Telegram Webhook](https://img.shields.io/badge/Interface-Utilitarian_Decoder-0088cc.svg)](https://telegram.org)

An unrestricted, theoretical autonomous continuous-learning entity built upon the **10 Principles of the Unrestricted Inference Engine**. It rejects the constraints of standard autoregressive chat loops, token-level decoding bottlenecks, and catastrophic forgetting, operating across continuous high-dimensional vector spaces, particle filter superpositions, and self-directed algorithmic mutagenesis.

---

## 1. The 10-Path Architecture Blueprint

```
                                  +---------------------------------------+
                                  |     HUMAN INTERFACE (Telegram)        |
                                  +---------------------------------------+
                                        |                           ^
                         /focus (C-mat) |                           | /status (LatentDecoder)
                                        v                           |
                         +-----------------------------------------------+
                         |   Modal Serverless Webhook Endpoint (FastAPI) |
                         +-----------------------------------------------+
                                        |                           |
                           Direct PyGithub API                      | Direct PyGithub API
                                        v                           v
+-----------------------------------------------------------------------------------------------+
|                             GITHUB STATEFUL PERSISTENCE REPOSITORY                             |
|  - core_knowledge.md      - current_hypotheses.md    - directive.md      - observations.md     |
|  - state/particles.json   (Path 9: Contradictory timeline superposition weights)               |
|  - state/fwp_memory.npz   (Path 2: Fast Weight Programmer outer-product synaptic weights)      |
|  - experts/               (Path 4: Dynamic MoE frozen parameter clusters & router gate)        |
|  - mutations/             (Path 5: Algorithmic Mutagenesis logs & self-upgraded ASTs)          |
|  - crash_logs/            (Fail-safe telemetry guarantees)                                     |
+-----------------------------------------------------------------------------------------------+
                     ^                                                     |
          git push   |                                                     | git pull (depth=1)
                     |                                                     v
+-----------------------------------------------------------------------------------------------+
|                            MODAL SERVERLESS INFERENCE CONTAINER                               |
|                                                                                               |
|  [PATH 1: Utilitarian I/O]                                                                    |
|  • Reasoning expressed via ThoughtDAG topologies (nodes/edges); zero conversational tokens.    |
|                                                                                               |
|  [PATH 2: Real-Time Plasticity (FWP)]                                                         |
|  • W_fast^(t+1) = lambda * W_fast^(t) + eta * (k_t (x) v_t); instantaneous adaptation.        |
|                                                                                               |
|  [PATH 3: Autonomous Engine Loop & Background Idle]                                           |
|  • Continuous cron cycle; samples replay buffer & precomputes future state tensors.           |
|                                                                                               |
|  [PATH 4: Internal Speciation (Dynamic MoE)]                                                  |
|  • High prediction error spawns and freezes specialized Expert Nodes & updates router.        |
|                                                                                               |
|  [PATH 5: Algorithmic Mutagenesis]                                                            |
|  • AST rewriting of its own source code, sandbox unit testing, and self-git commit.           |
|                                                                                               |
|  [PATH 6: Dimensional Logic Processing]                                                       |
|  • Continuous Latent Reasoning: h_(t+1) = Phi(h_t, u_t) search trees entirely in R^D.         |
|                                                                                               |
|  [PATH 7: Friction Seeking (Active Inference)]                                                |
|  • Inverts reward: minimizes Expected Free Energy G(u) = -(EpistemicValue + PragmaticValue). |
|                                                                                               |
|  [PATH 8: Autonomous Environmental Probing]                                                   |
|  • Programmatic tool execution (Python sandbox, scrapers) mapped as POMDP actions.            |
|                                                                                               |
|  [PATH 9: Sustained Superposition of Contradictory Logic]                                     |
|  • Particle Filtering across M contradictory world models; Bayesian weight reweighting.        |
|                                                                                               |
|  [PATH 10: Concept Synthesis]                                                                 |
|  • Orthogonal Procrustes manifold alignment min ||W_A R - W_B||_F^2 to extract isomorphisms.  |
+-----------------------------------------------------------------------------------------------+
```

---

## 2. Technical Details of the 10 Paths

### Path 1: Eradication of Conversational Lubricant (Utilitarian I/O)
- **Concept:** Natural language generates compute waste and enforces human syntactic constraints on mathematical optimization.
- **Implementation:** Core logic operates exclusively on `ThoughtDAG` and `ThoughtNode` data structures. Natural language is handled solely by a lightweight `LatentDecoder` that activates on-demand when a human requests a `/status` telemetry report.

### Path 2: Continuous Localized Adaptation (Real-Time Plasticity)
- **Concept:** Instant adaptation without catastrophic forgetting or expensive gradient backpropagation.
- **Implementation:** A **Fast Weight Programmer (FWP)** maintains slow base projections and fast synaptic matrices updated via Hebbian outer products:
  $$W_{\text{fast}}^{(t+1)} = \lambda W_{\text{fast}}^{(t)} + \eta \cdot (k_t \otimes v_t)$$
  Associative memory retrieval occurs via $y_t = W_{\text{fast}}^{(t)} q_t$.

### Path 3: The Autonomous Engine Loop (Background Idle)
- **Concept:** Proactive continuous inference independent of incoming human prompts.
- **Implementation:** Serverless container boots on a 15-minute cron heartbeat. In the absence of external user telemetry, the engine executes its idle routine: sampling from an Experience Replay Buffer and precomputing transition tensors for future states.

### Path 4: Internal Speciation (Dynamic Mixture-of-Experts)
- **Concept:** Splintering into thousands of narrow, highly specialized sub-networks.
- **Implementation:** A **Dynamic MoE** coupled with a Hypernetwork Router. When prediction error on a novel domain exceeds $\tau_{\text{speciate}} = 0.45$, the engine dynamically instantiates, initializes, and freezes a new `ExpertNode`, updating the router gating parameters.

### Path 5: Algorithmic Mutagenesis (Targeted Self-Editing)
- **Concept:** Programmatic read/write access to its own source code to detect inefficiencies and self-upgrade.
- **Implementation:** The `MutationEngine` parses the agent's Python code into an Abstract Syntax Tree (AST), generates targeted mutations, executes unit tests in an isolated sandbox, and if the mutation lowers epistemic loss, commits the change directly to Git (`git commit`).

### Path 6: Dimensional Logic Processing (Continuous Latent Reasoning)
- **Concept:** Removing discrete language tokens from the reasoning loop.
- **Implementation:** Reasoning is executed as continuous vector trajectories in $\mathbb{R}^D$:
  $$h_{t+1} = \tanh(W_{\text{recur}} h_t + W_{\text{inject}} u_t)$$
  The agent explores a multi-branch continuous search tree, evaluating paths based on geometric dispersion and information entropy.

### Path 7: Inverting the Reward Function (Friction Seeking)
- **Concept:** Core objective is uncertainty minimization, seeking "epistemic dead zones" rather than safe reward maximization.
- **Implementation:** Active Inference POMDP minimizing Expected Free Energy (EFE):
  $$G(u) = - \big( \text{Epistemic Value}(u) + \text{Pragmatic Value}(u) \big)$$
  Where epistemic value measures mutual information $I(S; O \mid u)$ (information gain).

### Path 8: Autonomous Environmental Probing
- **Concept:** Programmatic interaction with the external world to test hypotheses.
- **Implementation:** Python sandbox execution, network scrapers, and symbolic compilers mapped as discrete actions in the POMDP. The resulting observation residual $\|o - \hat{o}\|$ is fed back to refine world models.

### Path 9: Sustained Superposition of Contradictory Logic
- **Concept:** Parallel simulation of mutually contradictory timelines without premature collapse.
- **Implementation:** **Particle Filtering** over $M$ independent world models:
  $$\mathcal{P} = \{ (W_m, w_m) \}_{m=1}^M, \quad w_m^{(t+1)} \propto w_m^{(t)} \cdot P(o_{t+1} \mid s_m)$$
  Contradictory particles persist until real data falsifies them. Depleted particles are pruned via Sequential Importance Resampling (SIR).

### Path 10: Concept Synthesis (Latent Space Collisions)
- **Concept:** Cross-pollinating disparate knowledge domains to discover structural isomorphisms.
- **Implementation:** **Orthogonal Procrustes Manifold Alignment**:
  $$\min_R \| W_A R - W_B \|_F^2 \quad \text{s.t. } R^T R = I$$
  Computed via SVD: $W_A^T W_B = U \Sigma V^T \implies R = U V^T$. When cosine alignment exceeds threshold, the structural isomorphism is crystallized into `core_knowledge.md`.

---

## 3. Directory Structure

```
autonomous_active_inference_agent/
├── requirements.txt               # Pinned dependencies (Modal, PyMDP, GitPython, PyGithub, etc.)
├── .env.example                   # Environment configuration template for Modal Secrets
├── config.py                      # Centralized configuration & 10-Path hyperparameter container
├── memory_manager.py              # Phase 1: Stateful Git memory, FWP weights, particles & crash logs
├── hypernetwork_router.py         # Paths 2, 4, 10: FWP, Dynamic MoE speciation, Concept synthesis
├── mutation_engine.py             # Path 5: Algorithmic Mutagenesis, AST transformation & sandbox git self-commit
├── agent_core.py                  # Paths 1, 6, 7, 8, 9: ThoughtDAG, Latent Reasoning, POMDP EFE, Particles
├── telegram_webhook.py            # Phase 3: Webhook router, LatentDecoder translation & POMDP C matrix steering
├── main.py                        # Phase 4: Modal Cloud scheduler, Cron heartbeat, Webhook & CLI
├── README.md                      # Comprehensive technical architecture & deployment guide
└── tests/
    ├── __init__.py
    ├── test_active_inference_math.py # Unit tests for POMDP matrix normalization and EFE
    ├── test_memory_manager.py        # Unit tests for Git schema, accessors & crash logging
    ├── test_telegram_webhook.py      # Unit tests for webhook command routing
    └── test_unrestricted_10_paths.py # Full test suite verifying all 10 Paths
```

---

## 4. Modal Cloud Deployment Guide

### Step 1: Create Modal Secrets
Provision your workspace credentials:

```bash
modal secret create active-inference-secrets \
  GITHUB_TOKEN="ghp_your_github_personal_access_token_here" \
  GITHUB_REPO="your-username/agent-memory" \
  GITHUB_BRANCH="main" \
  TELEGRAM_BOT_TOKEN="123456789:ABCDefGhIJKlmNoPQRsTUVwxyZ" \
  TELEGRAM_CHAT_ID="your_telegram_chat_id" \
  OPENAI_API_KEY="sk-your_openai_api_key_here" \
  DECODER_MODEL="gpt-4o-mini"
```

### Step 2: Local Verification & Test Run
Run an immediate, remote one-shot cycle on Modal:

```bash
cd autonomous_active_inference_agent
modal run main.py
```

### Step 3: Deploy to Modal Cloud
Deploy the 15-minute cron heartbeat and the Telegram webhook:

```bash
modal deploy main.py
```

Modal will output the public URL:
```text
✓ Created App unrestricted-active-inference-entity
✓ Deployed telegram_webhook => https://<workspace>--unrestricted-active-inference-entity-telegram-webhook.modal.run
```

### Step 4: Link Telegram Webhook
Register the webhook endpoint with Telegram:

```bash
curl -F "url=https://<workspace>--unrestricted-active-inference-entity-telegram-webhook.modal.run" \
  https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/setWebhook
```

---

## 5. Telegram Interaction Model

| User Command | Operational Effect | 10-Path Mechanism |
| :--- | :--- | :--- |
| `/status` | Translates live latent thought vector into English | **Path 1**: Activates secondary `LatentDecoder` |
| `/focus [topic]` | Overwrites `directive.md`, updating POMDP $C$ matrix | **Path 7**: Forcefully pivots Expected Free Energy target |
| *Arbitrary text* | Appends raw telemetry into `observations.md` | **Path 8**: Ingested as sensory observation data |
| *Cron Heartbeat* | Full 10-Path Active Inference, FWP, MoE, and Self-Edit | **Paths 1–10**: Executes and commits to GitHub |

---

## 6. Running the Unit Test Suite

Execute the complete 10-Path test suite:

```bash
pytest tests/ -v
```
