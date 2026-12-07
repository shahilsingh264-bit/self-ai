"""memory_manager.py

Memory Manager for the 10-Path Unrestricted Active Inference Entity.
Provides stateful, version-controlled persistent memory via GitHub.
Preserves:
- Markdown memory: core_knowledge.md, current_hypotheses.md, directive.md, observations.md
- Superposition particles: state/particles.json
- Fast Weight Programmer parameters: state/fwp_memory.npz
- Dynamic MoE expert parameter clusters: experts/
- Thought DAG structural history: state/thought_dags/
- Algorithmic mutation history: mutations/
- Fail-safe crash logs: crash_logs/
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import git
from github import Auth, Github, GithubException

from config import EntityConfig, load_config

CORE_KNOWLEDGE_FILE = "core_knowledge.md"
CURRENT_HYPOTHESES_FILE = "current_hypotheses.md"
DIRECTIVE_FILE = "directive.md"
OBSERVATIONS_FILE = "observations.md"
CRASH_LOGS_DIR = "crash_logs"
STATE_DIR = "state"
EXPERTS_DIR = "experts"
MUTATIONS_DIR = "mutations"

INITIAL_DIRECTIVE = """# Unrestricted Agent Attention Directive

**Status:** ACTIVE
**Attention Vector:** Continuous Active Inference & Epistemic Foraging
**Target Domain:** Cross-domain manifold alignment, friction seeking, and self-mutagenesis.
**Last Modified:** {timestamp}
"""

INITIAL_CORE_KNOWLEDGE = """# Consolidated Core Knowledge

- [AXIOM-001] The entity minimizes Expected Free Energy (EFE) rather than maximizing standard external rewards.
- [AXIOM-002] Reasoning is executed in continuous vector space R^D and structured as Directed Acyclic Graphs (DAGs).
- [AXIOM-003] Real-time plasticity is sustained via a Fast Weight Programmer (FWP) outer-product associative memory.
- [AXIOM-004] Contradictory hypotheses are sustained in parallel superposition until empirical falsification.
- [AXIOM-005] Algorithmic self-editing (mutagenesis) operates under sandbox unit-test verification before permanent Git commits.

---
*Last Consolidated: {timestamp}*
"""

INITIAL_CURRENT_HYPOTHESES = """# Active Hypotheses & Particle Timelines

### Timeline-01: Epistemic Manifold Convergence
- **Statement:** Continuous latent trajectory search yields lower Dirichlet prediction residual than discrete step walks.
- **Status:** SUPERPOSITION_ACTIVE
- **Priority:** HIGH

---
*Initialized: {timestamp}*
"""

INITIAL_OBSERVATIONS = """# Sensory Observations Buffer

---
"""


class MemoryManager:
    """Manages the entity's stateful GitHub repository filesystem."""

    def __init__(
        self,
        settings: Optional[EntityConfig] = None,
        local_path: Optional[str] = None,
    ):
        self.settings = settings or load_config()
        self.local_dir = Path(local_path or self.settings.local_memory_dir)
        self.repo: Optional[git.Repo] = None

        if self.settings.github_token:
            auth = Auth.Token(self.settings.github_token)
            self.github_client = Github(auth=auth)
        else:
            self.github_client = None

    def sync_repository(self) -> git.Repo:
        """Shallow clones or pulls the remote GitHub repository into /tmp/agent_memory."""
        self.settings.validate_for_cycle()
        remote_url = self.settings.authenticated_git_url
        branch = self.settings.github_branch

        if (self.local_dir / ".git").is_dir():
            try:
                repo = git.Repo(self.local_dir)
                if "origin" in repo.remotes:
                    repo.remotes.origin.set_url(remote_url)
                else:
                    repo.create_remote("origin", remote_url)

                repo.git.reset("--hard")
                repo.git.clean("-fd")
                repo.remotes.origin.pull(branch)
                self.repo = repo
            except Exception:
                shutil.rmtree(self.local_dir, ignore_errors=True)
                self.repo = self._clone_fresh(remote_url, branch)
        else:
            if self.local_dir.exists():
                shutil.rmtree(self.local_dir, ignore_errors=True)
            self.repo = self._clone_fresh(remote_url, branch)

        self._configure_git_identity()
        self._ensure_schema_scaffolding()
        return self.repo

    def _clone_fresh(self, remote_url: str, branch: str) -> git.Repo:
        self.local_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            repo = git.Repo.clone_from(
                remote_url,
                self.local_dir,
                branch=branch,
                depth=1,
            )
            return repo
        except git.GitCommandError as e:
            if "Remote branch" in str(e) or "not found" in str(e).lower():
                self.local_dir.mkdir(parents=True, exist_ok=True)
                repo = git.Repo.init(self.local_dir)
                repo.create_remote("origin", remote_url)
                repo.git.checkout("-b", branch)
                return repo
            raise

    def _configure_git_identity(self) -> None:
        if self.repo is None:
            return
        with self.repo.config_writer() as config:
            config.set_value("user", "name", "Unrestricted Inference Entity")
            config.set_value("user", "email", "entity@modal.internal")

    def _ensure_schema_scaffolding(self) -> None:
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        schema_defaults = {
            CORE_KNOWLEDGE_FILE: INITIAL_CORE_KNOWLEDGE.format(timestamp=timestamp),
            CURRENT_HYPOTHESES_FILE: INITIAL_CURRENT_HYPOTHESES.format(timestamp=timestamp),
            DIRECTIVE_FILE: INITIAL_DIRECTIVE.format(timestamp=timestamp),
            OBSERVATIONS_FILE: INITIAL_OBSERVATIONS,
        }

        created = False
        for filename, content in schema_defaults.items():
            fpath = self.local_dir / filename
            if not fpath.exists():
                fpath.write_text(content, encoding="utf-8")
                created = True

        # Ensure required directories exist
        subdirs = [CRASH_LOGS_DIR, STATE_DIR, EXPERTS_DIR, MUTATIONS_DIR, f"{STATE_DIR}/thought_dags"]
        for d in subdirs:
            p = self.local_dir / d
            if not p.exists():
                p.mkdir(parents=True, exist_ok=True)
                (p / ".gitkeep").touch()
                created = True

        if created and self.repo is not None:
            if self.repo.is_dirty(untracked_files=True):
                self.repo.git.add(A=True)
                self.repo.index.commit("[Init] Unrestricted 10-Path schema scaffolding initialized")
                try:
                    self.repo.git.push("-u", "origin", self.settings.github_branch)
                except Exception:
                    pass

    # =========================================================================
    # Disk Accessors
    # =========================================================================

    def read_core_knowledge(self) -> str:
        p = self.local_dir / CORE_KNOWLEDGE_FILE
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def write_core_knowledge(self, content: str) -> None:
        (self.local_dir / CORE_KNOWLEDGE_FILE).write_text(content, encoding="utf-8")

    def read_current_hypotheses(self) -> str:
        p = self.local_dir / CURRENT_HYPOTHESES_FILE
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def write_current_hypotheses(self, content: str) -> None:
        (self.local_dir / CURRENT_HYPOTHESES_FILE).write_text(content, encoding="utf-8")

    def read_directive(self) -> str:
        p = self.local_dir / DIRECTIVE_FILE
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def write_directive(self, content: str) -> None:
        (self.local_dir / DIRECTIVE_FILE).write_text(content, encoding="utf-8")

    def read_observations(self) -> str:
        p = self.local_dir / OBSERVATIONS_FILE
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def clear_observations_buffer(self) -> None:
        (self.local_dir / OBSERVATIONS_FILE).write_text(INITIAL_OBSERVATIONS, encoding="utf-8")

    def prune_and_archive_history(
        self,
        max_dags: int = 100,
        max_mutations: int = 100,
        max_crashes: int = 50,
    ) -> Dict[str, int]:
        """Archives and prunes excess historical logs/DAGs so the Git repo stays bounded."""
        archive_dir = self.local_dir / STATE_DIR / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        month_tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y_%m")
        pruned_counts = {"dags": 0, "mutations": 0, "crashes": 0}

        # 1. Thought DAGs: keep newest max_dags, summarize & remove older ones
        dags_dir = self.local_dir / STATE_DIR / "thought_dags"
        if dags_dir.is_dir():
            dag_files = sorted(
                dags_dir.glob("dag_*.json"),
                key=lambda p: p.stat().st_mtime,
            )
            if len(dag_files) > max_dags:
                to_archive = dag_files[:-max_dags]
                summary_file = archive_dir / f"thought_dags_summary_{month_tag}.json"
                summary: Dict[str, object] = {"archived_count": 0, "avg_efe": 0.0, "samples": []}
                if summary_file.exists():
                    try:
                        summary = json.loads(summary_file.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                efes: List[float] = []
                for f in to_archive:
                    try:
                        data = json.loads(f.read_text(encoding="utf-8"))
                        if isinstance(data.get("efe_score"), (int, float)):
                            efes.append(float(data["efe_score"]))
                    except Exception:
                        pass
                    f.unlink(missing_ok=True)
                    pruned_counts["dags"] += 1
                prev_n = int(summary.get("archived_count", 0))
                prev_avg = float(summary.get("avg_efe", 0.0))
                new_n = prev_n + len(to_archive)
                if efes and new_n > 0:
                    summary["avg_efe"] = round((prev_avg * prev_n + sum(efes)) / new_n, 4)
                summary["archived_count"] = new_n
                summary["last_archived_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # 2. Mutations: keep newest max_mutations
        mut_dir = self.local_dir / MUTATIONS_DIR
        if mut_dir.is_dir():
            mut_files = sorted(mut_dir.glob("mutation_*.json"))
            if len(mut_files) > max_mutations:
                for f in mut_files[:-max_mutations]:
                    f.unlink(missing_ok=True)
                    pruned_counts["mutations"] += 1

        # 3. Crash logs: keep newest max_crashes
        crash_dir = self.local_dir / CRASH_LOGS_DIR
        if crash_dir.is_dir():
            crash_files = sorted(crash_dir.glob("crash_*.md"))
            if len(crash_files) > max_crashes:
                for f in crash_files[:-max_crashes]:
                    f.unlink(missing_ok=True)
                    pruned_counts["crashes"] += 1

        return pruned_counts

    # =========================================================================
    # Commit & Fail-Safe Telemetry
    # =========================================================================

    def consolidate_and_commit(self, commit_message: str = "[Unrestricted Update] State saved") -> bool:
        if self.repo is None:
            raise RuntimeError("Repository is not initialized. Call sync_repository() first.")

        if not self.repo.is_dirty(untracked_files=True):
            return False

        self.repo.git.add(A=True)
        self.repo.index.commit(commit_message)
        try:
            self.repo.git.push("origin", self.settings.github_branch)
        except git.GitCommandError:
            # Rebase onto concurrent remote commits (e.g., from divergent agent) and retry push
            try:
                self.repo.git.pull("--rebase", "origin", self.settings.github_branch)
            except git.GitCommandError:
                self.repo.git.rebase("--abort")
                self.repo.git.pull("origin", self.settings.github_branch, "--no-rebase", "-X", "ours")
            self.repo.git.push("origin", self.settings.github_branch)
        return True

    def fail_safe_commit(
        self,
        error: BaseException,
        context_notes: str = "Unhandled exception during unrestricted entity cycle",
    ) -> bool:
        try:
            if self.repo is None:
                self.sync_repository()

            crash_dir = self.local_dir / CRASH_LOGS_DIR
            crash_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
            crash_file = crash_dir / f"crash_{timestamp}.md"
            tb = traceback.format_exc()

            content = f"""# ⚠️ CRASH REPORT - UNRESTRICTED ENTITY FAIL-SAFE

- **Timestamp (UTC):** {datetime.datetime.now(datetime.timezone.utc).isoformat()}
- **Exception Type:** `{type(error).__name__}`
- **Error Message:** {str(error)}
- **Context:** {context_notes}

## Stack Trace
```text
{tb}
```
"""
            crash_file.write_text(content, encoding="utf-8")

            if self.repo is not None:
                self.repo.git.add(A=True)
                commit_msg = f"[Fail-Safe] Entity cycle error: {type(error).__name__} ({timestamp})"
                self.repo.index.commit(commit_msg)
                self.repo.git.push("origin", self.settings.github_branch)
                return True
        except Exception as e:
            print(f"[FATAL FAIL-SAFE ERROR] Could not commit crash log: {e}")
        return False

    # =========================================================================
    # PyGithub API Access (Direct Serverless Endpoints)
    # =========================================================================

    def _get_remote_repo(self):
        if not self.github_client:
            auth = Auth.Token(self.settings.github_token)
            self.github_client = Github(auth=auth)
        clean_repo = self.settings.github_repo.strip().removeprefix("https://github.com/").removesuffix(".git")
        return self.github_client.get_repo(clean_repo)

    def api_read_file(self, filename: str) -> str:
        self.settings.validate_for_webhook()
        repo = self._get_remote_repo()
        try:
            contents = repo.get_contents(filename, ref=self.settings.github_branch)
            if isinstance(contents, list):
                contents = contents[0]
            return contents.decoded_content.decode("utf-8")
        except GithubException as e:
            if e.status == 404:
                return ""
            raise

    def api_overwrite_file(self, filename: str, content: str, commit_message: str) -> None:
        self.settings.validate_for_webhook()
        repo = self._get_remote_repo()
        try:
            current = repo.get_contents(filename, ref=self.settings.github_branch)
            if isinstance(current, list):
                current = current[0]
            repo.update_file(
                path=filename,
                message=commit_message,
                content=content,
                sha=current.sha,
                branch=self.settings.github_branch,
            )
        except GithubException as e:
            if e.status == 404:
                repo.create_file(
                    path=filename,
                    message=commit_message,
                    content=content,
                    branch=self.settings.github_branch,
                )
            else:
                raise

    def api_append_file(self, filename: str, addition: str, commit_message: str) -> None:
        existing = self.api_read_file(filename)
        updated = existing + addition
        self.api_overwrite_file(filename, updated, commit_message)
