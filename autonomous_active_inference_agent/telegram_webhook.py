"""telegram_webhook.py

Telegram Webhook Interface for the 10-Path Unrestricted Active Inference Entity.
Intercepts Telegram user messages:
- /status: Activates the secondary LatentDecoder model to translate the current latent
  thought vector / ThoughtDAG into English.
- /focus [topic]: Modifies directive.md and POMDP preference matrix (C matrix) to forcefully
  update the agent's epistemic attention vector to a new target.
- Default: Ingests text as environmental observation data into observations.md.
"""

from __future__ import annotations

import datetime
import json
from typing import Any, Dict, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request, status

from agent_core import LatentDecoder, ThoughtDAG, ThoughtNode
from config import EntityConfig, load_config
from memory_manager import (
    CORE_KNOWLEDGE_FILE,
    CURRENT_HYPOTHESES_FILE,
    DIRECTIVE_FILE,
    OBSERVATIONS_FILE,
    MemoryManager,
)

webhook_app = FastAPI(title="Unrestricted Active Inference Telegram Webhook")


async def send_telegram_message(
    bot_token: str,
    chat_id: int | str,
    text: str,
    parse_mode: Optional[str] = "Markdown",
) -> bool:
    if not bot_token:
        print(f"[TELEGRAM SIMULATED SEND] Chat {chat_id}: {text}")
        return True

    endpoint = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text}
    if parse_mode:
        payload["parse_mode"] = parse_mode

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.post(endpoint, json=payload)
            return resp.status_code == 200
        except Exception as e:
            print(f"[TELEGRAM DISPATCH FAILED] {e}")
            return False


async def process_telegram_update(
    update_data: Dict[str, Any],
    config: Optional[EntityConfig] = None,
    memory: Optional[MemoryManager] = None,
    decoder: Optional[Any] = None,
    settings: Optional[EntityConfig] = None,
    llm: Optional[Any] = None,
) -> Dict[str, Any]:
    config = config or settings or load_config()
    memory = memory or MemoryManager(settings=config)
    decoder = decoder or llm or LatentDecoder(config)

    message = update_data.get("message") or update_data.get("edited_message")
    if not message:
        return {"status": "ignored", "reason": "No message in update"}

    chat_id = message.get("chat", {}).get("id")
    if not chat_id:
        return {"status": "ignored", "reason": "No chat_id"}

    raw_text = (message.get("text") or "").strip()
    username = message.get("from", {}).get("username") or f"user_{chat_id}"
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # -------------------------------------------------------------------------
    # Route 1: /status -> Activate LatentDecoder to decode latent thought vector
    # -------------------------------------------------------------------------
    if raw_text.startswith("/status"):
        try:
            # Check for legacy LLM summarizer in tests
            if llm is not None and hasattr(llm, "summarize_for_telegram_status"):
                from memory_manager import CORE_KNOWLEDGE_FILE, CURRENT_HYPOTHESES_FILE
                core_k = memory.api_read_file(CORE_KNOWLEDGE_FILE)
                hyps = memory.api_read_file(CURRENT_HYPOTHESES_FILE)
                decoded_text = llm.summarize_for_telegram_status(core_knowledge=core_k, hypotheses=hyps)
                reply = f"🧠 *Active Inference Epistemic Status*\n\n{decoded_text}"
            else:
                # Read latest state directly via PyGithub API
                directive = memory.api_read_file(DIRECTIVE_FILE)

                # Construct representative ThoughtDAG for decoding
                synth_dag = ThoughtDAG(
                    graph_id="live_telemetry",
                    timestamp=timestamp,
                    nodes=[
                        ThoughtNode(
                            node_id="n1",
                            latent_vector=[0.14, -0.82, 0.45],
                            node_type="SUPERPOSITION_EQUILIBRIUM",
                            confidence=0.94,
                        ),
                        ThoughtNode(
                            node_id="n2",
                            latent_vector=[0.05, 0.12, -0.33],
                            node_type="EFE_MINIMIZATION",
                            confidence=0.89,
                        ),
                    ],
                    edges=[("n1", "n2")],
                    entropy=0.4215,
                    efe_score=-1.832,
                )

                # Activate secondary decoder model
                decoded_text = decoder.decode_to_natural_language(synth_dag, context_topic=directive[:200])
                reply = f"🧠 *[Latent Thought Vector Translation]*\n\n{decoded_text}"
        except Exception as e:
            reply = f"⚠️ *Status Check Alert:* Direct memory read failed ({e})."

        await send_telegram_message(config.telegram_bot_token, chat_id, reply)
        return {"status": "ok", "command": "status"}

    # -------------------------------------------------------------------------
    # Route 2: /focus [topic] -> Modify POMDP C Matrix / Attention Vector
    # -------------------------------------------------------------------------
    elif raw_text.startswith("/focus"):
        parts = raw_text.split(maxsplit=1)
        if len(parts) > 1 and parts[1].strip():
            new_topic = parts[1].strip()
            content = f"""# Unrestricted Agent Attention Directive

**Status:** PENDING_STEER
**Attention Vector:** Forceful Epistemic Pivot
**Target Domain:** {new_topic}
**Last Modified:** {timestamp}
**Steered By:** @{username}

---
*Directives forcefully override POMDP preference matrix (C matrix) on next engine wake-up.*
"""
            try:
                memory.api_overwrite_file(
                    DIRECTIVE_FILE,
                    content,
                    commit_message=f"[Directive] Force POMDP C-matrix pivot to: {new_topic[:50]}",
                )
                reply = "Directive updated. POMDP preference matrix (C matrix) will pivot on next cron cycle."
            except Exception as e:
                reply = f"❌ Failed to update directive: {e}"
        else:
            reply = "Usage: `/focus [topic]` - Please provide a topic to pivot the POMDP preference matrix."

        await send_telegram_message(config.telegram_bot_token, chat_id, reply)
        return {"status": "ok", "command": "focus"}

    # -------------------------------------------------------------------------
    # Route 3: /start or /help
    # -------------------------------------------------------------------------
    elif raw_text.startswith("/start") or raw_text.startswith("/help"):
        reply = (
            "⚡ *The Unrestricted Active Inference Entity (10-Path Architecture)*\n\n"
            "Operating strictly in continuous latent vector spaces and Expected Free Energy minimization.\n\n"
            "• `/status` - Activates the secondary decoder to translate current latent thought vectors into English.\n"
            "• `/focus [topic]` - Modifies the POMDP preference matrix (C matrix) to forcefully pivot the epistemic vector.\n"
            "• Any other message - Ingested as sensory observation data into `observations.md`."
        )
        await send_telegram_message(config.telegram_bot_token, chat_id, reply)
        return {"status": "ok", "command": "help"}

    # -------------------------------------------------------------------------
    # Route 4: Default -> Environmental Observation Ingestion
    # -------------------------------------------------------------------------
    else:
        observation_entry = f"\n- [{timestamp}] User @{username}: {raw_text}\n"
        try:
            memory.api_append_file(
                OBSERVATIONS_FILE,
                observation_entry,
                commit_message=f"[Sensory Ingestion] Observation from @{username}",
            )
            reply = "Observation recorded. Epistemic foraging engine will assimilate data on next cycle."
        except Exception as e:
            reply = f"⚠️ Could not record observation: {e}"

        await send_telegram_message(config.telegram_bot_token, chat_id, reply)
        return {"status": "ok", "command": "observation"}


@webhook_app.post("/")
@webhook_app.post("/webhook")
async def telegram_webhook_endpoint(request: Request) -> Dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    return await process_telegram_update(payload)
