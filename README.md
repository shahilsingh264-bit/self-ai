# Autonomous Self-Improving AI (Dual-Engine Architecture)

1. **Divergent Reasoning & 5-Step Self-Improvement Engine (`divergent_autonomous_agent/`):**
   - Closed-loop 5-Step Meta-Reasoning Protocol (Think -> Challenge -> Act -> Reflect -> Improve + Lesson Learned)
   - Quantitative benchmark gate with automatic rollback on regression
   - Live literature grounding via Europe PMC & arXiv
   - Multi-key / multi-provider automatic AI failover router (Gemini + GitHub Models + OpenAI)
   - Automated monthly markdown log rotation & Telegram steering webhook (`/self_improve`, `/focus`, `/models`, `/probe`, `/arch`)

2. **10-Path Active Inference Entity (`autonomous_active_inference_agent/`):**
   - POMDP Expected Free Energy minimization, JEPA gradient learning (`state/jepa_weights.npz`), EWC, OGP, DNC external memory, FWP, Dynamic MoE, and AST Mutagenesis
   - Deterministic semantic state encoding, live literature probing, and automated history archival/pruning

## Security
All credentials are injected at runtime via Modal Secrets / `.env` (excluded via `.gitignore`).
