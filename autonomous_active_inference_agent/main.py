"""main.py

The Cloud Scheduler & Modal Orchestrator for the
10-Path Unrestricted Active Inference Entity.
Ties together:
1. Modal App & Container Image definition with system git, scientific and symbolic libraries.
2. 15-minute cron heartbeat scheduler executing the continuous 10-Path Active Inference engine.
3. Serverless FastAPI endpoint (@modal.fastapi_endpoint) for Telegram webhooks.
4. Fail-safe commit handlers ensuring telemetry is persisted to GitHub on any unhandled crash.
5. Modal Secrets management for zero-hardcoded-credential security.
"""

from __future__ import annotations

import asyncio
import os
import sys
import traceback
from typing import Any, Dict

import modal

from config import EntityConfig, load_config
from memory_manager import MemoryManager
from agent_core import UnrestrictedActiveInferenceEntity
from telegram_webhook import process_telegram_update, send_telegram_message

APP_NAME = "unrestricted-active-inference-entity"
SECRETS_NAME = "active-inference-secrets"

app = modal.App(APP_NAME)

# Container image with git system binary, PyMDP, scientific tensors, and FastAPI
entity_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "inferactively-pymdp",
        "numpy<2.0.0",
        "scipy",
        "gitpython",
        "pygithub",
        "fastapi[standard]",
        "httpx",
        "openai",
        "pydantic",
        "pytest",
        "google-genai",
    )
    .add_local_python_source(
        "config",
        "memory_manager",
        "agent_core",
        "hypernetwork_router",
        "mutation_engine",
        "telegram_webhook",
    )
)

entity_secrets = [
    modal.Secret.from_name(SECRETS_NAME),
    modal.Secret.from_name("gemini-api-key"),
]


def dispatch_telegram_alert(config: EntityConfig, message: str) -> None:
    """Dispatches asynchronous notification to Telegram if chat ID is configured."""
    if config.telegram_bot_token and config.telegram_chat_id:
        try:
            asyncio.run(send_telegram_message(config.telegram_bot_token, config.telegram_chat_id, message))
        except Exception as e:
            print(f"[TELEGRAM ALERT FAILED] {e}")


# =============================================================================
# Autonomous Heartbeat & Background Idle Engine (Paths 3, 7, 8, 9, 10, 5, 2, 4)
# =============================================================================

@app.function(
    image=entity_image,
    secrets=entity_secrets,
    schedule=modal.Cron("*/15 * * * *"),  # Autonomous 15-minute heartbeat
    timeout=600,
)
def scheduled_inference_heartbeat() -> Dict[str, Any]:
    """Autonomous Heartbeat Trigger.

    1. Boots fresh serverless container.
    2. Synchronizes continuous memory, particles, FWP weights, and MoE experts from GitHub.
    3. Runs Unrestricted Active Inference cycle:
       - Path 1: Utilitarian ThoughtDAG formulation.
       - Path 2: FWP real-time synaptic plasticity.
       - Path 3: Background idle sampling & precomputation.
       - Path 4: Dynamic MoE routing and speciation.
       - Path 5: Algorithmic mutagenesis sandbox tests & self-edits.
       - Path 6: Continuous latent reasoning tree search in R^D.
       - Path 7: POMDP Expected Free Energy minimization (friction seeking).
       - Path 8: Programmatic tool probing and residual feedback.
       - Path 9: Particle filter superposition update.
       - Path 10: Concept synthesis & manifold alignment.
    4. Commits all mutated code, particle distributions, and tensors back to GitHub.
    5. Shuts down container until next wake-up.
    """
    config = load_config()
    memory = MemoryManager(settings=config)

    print(f"[UNRESTRICTED HEARTBEAT] Container boot. Syncing repository: {config.github_repo}")

    try:
        entity = UnrestrictedActiveInferenceEntity(config=config)
        result = entity.run_cycle()

        print(f"[HEARTBEAT SUCCESS] Cycle {result['cycle_id']} completed.")
        print(f"Action: {result['action']} | EFE: {result['efe_score']:.4f} | Entropy: {result['entropy']:.4f}")
        print(f"Notes: {result['action_notes']}")

        # Send telemetry to user
        msg = f"""⚡ *[Unrestricted Active Inference Heartbeat]*
• **Cycle ID:** `{result['cycle_id']}`
• **Action:** `{result['action']}`
• **EFE Score:** `{result['efe_score']:.4f}`
• **Shannon Entropy:** `{result['entropy']:.4f}` bits
• **Superposition Particles:** `{result['superposition_particles']}`
• **Active Experts:** `{result['active_experts']}` (Speciated: `{result['speciated']}`)

*Decoded Latent Vector:*
{result['human_summary']}
"""
        dispatch_telegram_alert(config, msg)

        return {
            "status": "success",
            "cycle_id": result["cycle_id"],
            "action": result["action"],
            "efe_score": result["efe_score"],
            "entropy": result["entropy"],
            "notes": result["action_notes"],
        }

    except Exception as e:
        print(f"[HEARTBEAT FATAL ERROR] Cycle crashed: {e}", file=sys.stderr)
        traceback.print_exc()

        # Fail-Safe Commit: Persist crash telemetry to GitHub before container death
        print("[FAIL-SAFE] Committing crash telemetry to GitHub...")
        committed = memory.fail_safe_commit(
            error=e,
            context_notes="Crashed inside Modal scheduled_inference_heartbeat container.",
        )
        print(f"[FAIL-SAFE] Crash telemetry committed: {committed}")

        # Alert user
        alert = f"🚨 *[UNRESTRICTED ENTITY CRASH]*\n`{type(e).__name__}`: {str(e)[:200]}\nCrash telemetry pushed to GitHub."
        dispatch_telegram_alert(config, alert)

        raise


# =============================================================================
# Serverless FastAPI Webhook Endpoint
# =============================================================================

@app.function(
    image=entity_image,
    secrets=entity_secrets,
    timeout=60,
)
@modal.fastapi_endpoint(method="POST")
async def telegram_webhook(payload: dict) -> Dict[str, Any]:
    """Serverless FastAPI endpoint for Telegram updates.

    Routes:
    - /status: Activates LatentDecoder to decode latent vector into English.
    - /focus [topic]: Modifies directive.md and POMDP preference matrix (C matrix).
    - Any other text: Ingested as sensory observation into observations.md.
    """
    config = load_config()
    memory = MemoryManager(settings=config)
    result = await process_telegram_update(update_data=payload, config=config, memory=memory)
    return result


# =============================================================================
# Local CLI Verification Entrypoint
# =============================================================================

@app.local_entrypoint()
def run_manual_cycle():
    """Trigger a manual active inference cycle from local CLI: `modal run main.py`"""
    print("🚀 Triggering remote Unrestricted Active Inference cycle on Modal...")
    result = scheduled_inference_heartbeat.remote()
    print("🏁 Cycle Execution Complete:")
    print(result)


if __name__ == "__main__":
    print("Deploy via: modal deploy main.py")
    print("Test via:   modal run main.py")
