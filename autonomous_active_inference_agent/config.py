"""config.py

Centralized configuration and hyperparameter management for the
10-Path Unrestricted Active Inference Entity.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class EntityConfig:
    """Runtime configuration container loaded from Modal Secrets or environment."""

    # GitHub Credentials & Memory
    github_token: str
    github_repo: str
    github_branch: str = "main"
    local_memory_dir: str = "/tmp/agent_memory"

    # Telegram Bot Interface
    telegram_bot_token: str = ""
    telegram_chat_id: Optional[str] = None

    # Decoder / Translation Layer (Used ONLY at the human boundary)
    openai_api_key: str = ""
    gemini_api_key: str = ""
    gemini_api_key_backup: str = ""
    decoder_model: str = "gemini-2.5-flash"

    # Path 2: Fast Weight Programmer (Real-Time Plasticity)
    latent_dim: int = 64
    fwp_decay_lambda: float = 0.95
    fwp_learning_rate_eta: float = 0.10

    # Path 4: Internal Speciation (Dynamic MoE)
    speciation_threshold: float = 0.45
    max_expert_nodes: int = 32

    # Path 5: Algorithmic Mutagenesis
    enable_self_mutation: bool = True
    mutation_test_path: str = "tests"

    # Path 9: Superposition Particles
    particle_count: int = 8
    particle_resample_threshold: float = 0.50

    # Path 10: Concept Synthesis
    isomorphism_alignment_threshold: float = 0.70

    @property
    def authenticated_git_url(self) -> str:
        """Construct an authenticated HTTPS Git URL using the personal access token."""
        clean_repo = self.github_repo.strip().removeprefix("https://github.com/").removesuffix(".git")
        token = self.github_token.strip()
        return f"https://x-access-token:{token}@github.com/{clean_repo}.git"

    def validate_for_cycle(self) -> None:
        """Validate credentials required for the autonomous cycle."""
        missing = []
        if not self.github_token:
            missing.append("GITHUB_TOKEN (or GITHUB_PAT)")
        if not self.github_repo:
            missing.append("GITHUB_REPO")

        if missing:
            raise ValueError(
                f"Missing critical configuration variables: {', '.join(missing)}. "
                "Ensure these are set in Modal Secrets or environment variables."
            )

    def validate_for_webhook(self) -> None:
        """Validate credentials required for the Telegram webhook endpoint."""
        missing = []
        if not self.telegram_bot_token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not self.github_token:
            missing.append("GITHUB_TOKEN")
        if not self.github_repo:
            missing.append("GITHUB_REPO")

        if missing:
            raise ValueError(
                f"Missing critical configuration variables for Telegram webhook: {', '.join(missing)}. "
                "Ensure these are set in Modal Secrets or environment variables."
            )


def load_config() -> EntityConfig:
    """Load settings from environment variables."""
    token = (
        os.getenv("GITHUB_TOKEN")
        or os.getenv("GITHUB_PAT")
        or os.getenv("GH_TOKEN")
        or ""
    )
    repo = os.getenv("GITHUB_REPO") or ""
    branch = os.getenv("GITHUB_BRANCH", "main")
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")
    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    gemini_api_key_backup = os.getenv("GEMINI_API_KEY_BACKUP", "")
    decoder_model = os.getenv("DECODER_MODEL", "gemini-2.5-flash")
    local_dir = os.getenv("LOCAL_MEMORY_DIR", "/tmp/agent_memory")

    latent_dim = int(os.getenv("LATENT_DIM", "64"))
    speciation_threshold = float(os.getenv("SPECIATION_THRESHOLD", "0.45"))
    enable_mutation = os.getenv("ENABLE_SELF_MUTATION", "true").lower() in ("true", "1", "yes")

    return EntityConfig(
        github_token=token,
        github_repo=repo,
        github_branch=branch,
        local_memory_dir=local_dir,
        telegram_bot_token=telegram_token,
        telegram_chat_id=telegram_chat_id,
        openai_api_key=openai_api_key,
        gemini_api_key=gemini_api_key,
        gemini_api_key_backup=gemini_api_key_backup,
        decoder_model=decoder_model,
        latent_dim=latent_dim,
        speciation_threshold=speciation_threshold,
        enable_self_mutation=enable_mutation,
    )


# Backward compatibility alias
AgentSettings = EntityConfig

