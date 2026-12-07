"""test_memory_manager.py

Unit tests verifying Phase 1: The GitHub Memory Filesystem.
Tests local filesystem operations, schema scaffolding, read/write accessors,
and fail-safe crash telemetry logging.
"""

import sys
import tempfile
from pathlib import Path
import pytest
import git

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import AgentSettings
from memory_manager import (
    CORE_KNOWLEDGE_FILE,
    CURRENT_HYPOTHESES_FILE,
    DIRECTIVE_FILE,
    OBSERVATIONS_FILE,
    CRASH_LOGS_DIR,
    MemoryManager,
)


class TestMemoryManager:
    """Test suite for MemoryManager schema, git operations, and fail-safe commits."""

    def test_schema_scaffolding(self):
        """Verify that MemoryManager initializes core schema files when missing."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            settings = AgentSettings(
                github_token="mock_token",
                github_repo="mock_owner/mock_repo",
                local_memory_dir=tmp_dir,
            )
            manager = MemoryManager(settings=settings, local_path=tmp_dir)

            # Trigger schema initialization
            manager._ensure_schema_scaffolding()

            assert (Path(tmp_dir) / CORE_KNOWLEDGE_FILE).exists()
            assert (Path(tmp_dir) / CURRENT_HYPOTHESES_FILE).exists()
            assert (Path(tmp_dir) / DIRECTIVE_FILE).exists()
            assert (Path(tmp_dir) / OBSERVATIONS_FILE).exists()
            assert (Path(tmp_dir) / CRASH_LOGS_DIR).is_dir()

            # Verify contents
            core_content = manager.read_core_knowledge()
            assert "AXIOM-001" in core_content
            assert "Expected Free Energy" in core_content

            directive_content = manager.read_directive()
            assert "Agent Attention Directive" in directive_content

    def test_read_write_operations(self):
        """Verify reading and writing to memory files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            settings = AgentSettings(
                github_token="mock_token",
                github_repo="mock_owner/mock_repo",
                local_memory_dir=tmp_dir,
            )
            manager = MemoryManager(settings=settings, local_path=tmp_dir)
            manager._ensure_schema_scaffolding()

            # Test write and read directive
            test_directive = "# Custom Directive\nFocus: Epistemic Search"
            manager.write_directive(test_directive)
            assert manager.read_directive() == test_directive

            # Test write and read hypotheses
            test_hyp = "### Hypothesis-999: Test hypothesis"
            manager.write_current_hypotheses(test_hyp)
            assert manager.read_current_hypotheses() == test_hyp

            # Test write and read core knowledge
            test_core = "## Fact: Information gain reduces uncertainty"
            manager.write_core_knowledge(test_core)
            assert manager.read_core_knowledge() == test_core

    def test_fail_safe_crash_logging(self):
        """Verify that fail-safe commit logs crash tracebacks even during fatal errors."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Initialize a local Git repo for testing
            repo = git.Repo.init(tmp_dir)
            with repo.config_writer() as config:
                config.set_value("user", "name", "Test Agent")
                config.set_value("user", "email", "test@modal.internal")

            settings = AgentSettings(
                github_token="mock_token",
                github_repo="mock_owner/mock_repo",
                local_memory_dir=tmp_dir,
            )
            manager = MemoryManager(settings=settings, local_path=tmp_dir)
            manager.repo = repo
            manager._ensure_schema_scaffolding()

            # Simulate an unhandled exception
            try:
                raise ZeroDivisionError("Simulated singular matrix inversion in POMDP")
            except ZeroDivisionError as e:
                # Trigger fail-safe commit
                crash_dir = Path(tmp_dir) / CRASH_LOGS_DIR
                assert crash_dir.is_dir()

                # Call fail_safe_commit (mocking push to avoid network)
                from unittest.mock import patch
                with patch.object(git.cmd.Git, "push", return_value="", create=True):
                    committed = manager.fail_safe_commit(
                        error=e,
                        context_notes="Testing simulated POMDP engine crash",
                    )

                assert committed is True

                crash_files = list(crash_dir.glob("crash_*.md"))
                assert len(crash_files) == 1
                crash_content = crash_files[0].read_text(encoding="utf-8")
                assert "ZeroDivisionError" in crash_content
                assert "Simulated singular matrix inversion" in crash_content
                assert "Stack Trace" in crash_content
