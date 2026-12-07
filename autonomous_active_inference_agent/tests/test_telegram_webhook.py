"""test_telegram_webhook.py

Unit tests verifying Phase 3: The Telegram Webhook Interface.
Tests payload extraction, command routing for /status, /focus,
observation logging, and response formatting.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import asyncio
from config import AgentSettings
from telegram_webhook import process_telegram_update


class TestTelegramWebhook:
    """Test suite for Telegram webhook command routing and payload handling."""

    @patch("telegram_webhook.send_telegram_message", new_callable=AsyncMock)
    def test_status_command_routing(self, mock_send):
        """Verify /status reads files via PyGithub directly and does NOT trigger inference."""
        settings = AgentSettings(
            github_token="mock_token",
            github_repo="mock_owner/mock_repo",
            telegram_bot_token="mock_bot_token",
        )

        mock_memory = MagicMock()
        mock_memory.api_read_file.side_effect = lambda f: (
            "# Core Knowledge\n- [AXIOM-001] Verified truth."
            if "core" in f
            else "### Hypothesis-001\nStatus: UNVERIFIED"
        )

        mock_llm = MagicMock()
        mock_llm.summarize_for_telegram_status.return_value = (
            "The agent has confirmed AXIOM-001 regarding free energy. "
            "Currently, Hypothesis-001 is being tested via simulation."
        )

        payload = {
            "update_id": 10001,
            "message": {
                "message_id": 42,
                "from": {"id": 12345, "first_name": "Alice", "username": "alice"},
                "chat": {"id": 12345, "type": "private"},
                "text": "/status",
            },
        }

        result = asyncio.run(process_telegram_update(
            update_data=payload,
            settings=settings,
            memory=mock_memory,
            llm=mock_llm,
        ))

        assert result["status"] == "ok"
        assert result["command"] == "status"

        # PyGithub API was called directly for core knowledge and hypotheses
        assert mock_memory.api_read_file.call_count == 2
        mock_llm.summarize_for_telegram_status.assert_called_once()
        mock_send.assert_awaited_once()

        # Reply contains the 2-sentence summary
        sent_text = mock_send.await_args[0][2]
        assert "Active Inference Epistemic Status" in sent_text
        assert "AXIOM-001" in sent_text

    @patch("telegram_webhook.send_telegram_message", new_callable=AsyncMock)
    def test_focus_command_routing(self, mock_send):
        """Verify /focus [topic] updates directive.md in GitHub repository."""
        settings = AgentSettings(
            github_token="mock_token",
            github_repo="mock_owner/mock_repo",
            telegram_bot_token="mock_bot_token",
        )

        mock_memory = MagicMock()
        mock_llm = MagicMock()

        payload = {
            "update_id": 10002,
            "message": {
                "message_id": 43,
                "from": {"id": 12345, "username": "alice"},
                "chat": {"id": 12345, "type": "private"},
                "text": "/focus non-equilibrium thermodynamics",
            },
        }

        result = asyncio.run(process_telegram_update(
            update_data=payload,
            settings=settings,
            memory=mock_memory,
            llm=mock_llm,
        ))

        assert result["status"] == "ok"
        assert result["command"] == "focus"

        # Verified that api_overwrite_file was called on directive.md
        mock_memory.api_overwrite_file.assert_called_once()
        call_args = mock_memory.api_overwrite_file.call_args[0]
        assert call_args[0] == "directive.md"
        assert "non-equilibrium thermodynamics" in call_args[1]

        # Verified reply sent to user
        mock_send.assert_awaited_once()
        sent_text = mock_send.await_args[0][2]
        assert "Directive updated" in sent_text

    @patch("telegram_webhook.send_telegram_message", new_callable=AsyncMock)
    def test_observation_routing(self, mock_send):
        """Verify generic user messages are treated as sensory observations and appended to observations.md."""
        settings = AgentSettings(
            github_token="mock_token",
            github_repo="mock_owner/mock_repo",
            telegram_bot_token="mock_bot_token",
        )

        mock_memory = MagicMock()
        mock_llm = MagicMock()

        payload = {
            "update_id": 10003,
            "message": {
                "message_id": 44,
                "from": {"id": 12345, "username": "alice"},
                "chat": {"id": 12345, "type": "private"},
                "text": "Temperature sensor readings spiked by 2.3 standard deviations.",
            },
        }

        result = asyncio.run(process_telegram_update(
            update_data=payload,
            settings=settings,
            memory=mock_memory,
            llm=mock_llm,
        ))

        assert result["status"] == "ok"
        assert result["command"] == "observation"

        # Verified api_append_file was called on observations.md
        mock_memory.api_append_file.assert_called_once()
        call_args = mock_memory.api_append_file.call_args[0]
        assert call_args[0] == "observations.md"
        assert "Temperature sensor readings" in call_args[1]

        # Verified reply sent to user
        mock_send.assert_awaited_once()
        sent_text = mock_send.await_args[0][2]
        assert "Observation recorded" in sent_text
