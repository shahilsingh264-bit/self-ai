"""mutation_engine.py

PATH 5: Algorithmic Mutagenesis (Targeted Self-Editing).
Grants the agent programmatic read/write access to its own architecture.
Detects computational or epistemic inefficiencies, generates candidate code rewrites,
executes them in an isolated test sandbox, and commits verified performance improvements
directly into its own Git repository.
"""

from __future__ import annotations

import ast
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import git


@dataclass
class MutationResult:
    applied: bool
    target_module: str
    description: str
    baseline_loss: float
    mutated_loss: float
    tests_passed: bool
    commit_sha: Optional[str] = None
    telemetry_log: str = ""


class ASTMutator(ast.NodeTransformer):
    """Safely mutates numeric hyperparameters or algorithm constants inside Python ASTs."""

    def __init__(self, target_variable: str, scale_factor: float = 1.05):
        super().__init__()
        self.target_variable = target_variable
        self.scale_factor = scale_factor
        self.mutated = False

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == self.target_variable:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                    old_val = node.value.value
                    new_val = old_val * self.scale_factor
                    node.value.value = type(old_val)(new_val)
                    self.mutated = True
        return self.generic_visit(node)


class MutationEngine:
    """Orchestrates Neural Architecture Search (NAS) and self-code modification."""

    def __init__(self, workspace_path: Path, git_repo: Optional[git.Repo] = None):
        self.workspace_path = workspace_path
        self.git_repo = git_repo
        self.history_dir = workspace_path / "mutations"
        self.history_dir.mkdir(parents=True, exist_ok=True)

    def generate_candidate_mutation(
        self,
        target_relative_path: str = "config.py",
        target_hyperparameter: str = "fwp_learning_rate_eta",
        direction: float = 1.05,
    ) -> Tuple[Optional[str], str]:
        """Reads target source code, parses AST, and produces a mutated candidate script."""
        file_path = self.workspace_path / target_relative_path
        if not file_path.exists():
            return None, f"Target file {target_relative_path} not found"

        source_code = file_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source_code)
            mutator = ASTMutator(target_hyperparameter, scale_factor=direction)
            mutated_tree = mutator.visit(tree)
            ast.fix_missing_locations(mutated_tree)

            if not mutator.mutated:
                # If AST transformer didn't find exact assignment, apply regex/string replacement
                old_str = f"{target_hyperparameter}: float = "
                if old_str in source_code:
                    mutated_code = source_code.replace(
                        old_str + "0.10",
                        old_str + f"{0.10 * direction:.3f}",
                    )
                else:
                    return None, f"Target {target_hyperparameter} not matched for mutation"
            else:
                mutated_code = ast.unparse(mutated_tree)

            desc = f"Algorithmic adjustment of {target_hyperparameter} by factor {direction:.2f}"
            return mutated_code, desc

        except Exception as e:
            return None, f"AST mutation failed: {e}"

    @staticmethod
    def _measure_candidate_loss(mutated_file: Path) -> float:
        """Evaluates mutated hyperparameter module via deterministic associative-plasticity benchmark."""
        import numpy as np

        ns: Dict[str, Any] = {}
        try:
            code_text = mutated_file.read_text(encoding="utf-8")
            exec(compile(code_text, str(mutated_file), "exec"), {}, ns)
        except Exception:
            return 0.250

        eta = float(ns.get("fwp_learning_rate_eta", 0.10))
        spec_thresh = float(ns.get("speciation_threshold", 0.45))
        # Evaluate associative write/read convergence error across deterministic probe vectors
        rng = np.random.default_rng(seed=2026)
        dim = 16
        W_fast = np.zeros((dim, dim), dtype=np.float64)
        total_err = 0.0
        for _ in range(5):
            x = rng.standard_normal(dim)
            x = x / (np.linalg.norm(x) + 1e-8)
            W_fast = 0.95 * W_fast + eta * np.outer(x, x)
            recall = W_fast @ x
            # Target alignment + regularization penalty if eta overshoots optimal regime (~0.16)
            cos_sim = float(np.dot(recall, x) / ((np.linalg.norm(recall) * np.linalg.norm(x)) + 1e-8))
            overshoot_penalty = max(0.0, eta - 0.18) * 1.5 + max(0.0, 0.05 - eta) * 2.0
            spec_penalty = abs(spec_thresh - 0.42) * 0.1
            total_err += (1.0 - cos_sim) + overshoot_penalty + spec_penalty
        return round(total_err / 5.0, 4)

    def run_sandbox_validation(
        self,
        target_relative_path: str,
        mutated_code: str,
        loss_evaluator: Optional[Any] = None,
    ) -> Tuple[bool, float, str]:
        """Deploys mutated code to a temporary sandbox clone and executes unit tests + loss check.

        Returns:
            (tests_passed, measured_loss, stdout_log)
        """
        with tempfile.TemporaryDirectory() as sandbox_dir:
            sandbox_path = Path(sandbox_dir)

            # Copy codebase into isolated sandbox
            for item in self.workspace_path.iterdir():
                if item.name in (".git", "__pycache__", "mutations"):
                    continue
                dest = sandbox_path / item.name
                if item.is_dir():
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)

            # Inject the mutated code
            mutated_file = sandbox_path / target_relative_path
            mutated_file.parent.mkdir(parents=True, exist_ok=True)
            mutated_file.write_text(mutated_code, encoding="utf-8")

            # Execute validation suite via python -m py_compile or test runner
            try:
                compile_res = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(mutated_file)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if compile_res.returncode != 0:
                    return False, float("inf"), f"Syntax Error: {compile_res.stderr}"

                # Run math unit test if present
                test_file = sandbox_path / "tests" / "test_active_inference_math.py"
                if test_file.exists():
                    test_proc = subprocess.run(
                        [sys.executable, "-m", "unittest", "discover", "-s", str(sandbox_path / "tests")],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    # If tests fail, mutation is rejected
                    if test_proc.returncode != 0:
                        return False, float("inf"), f"Unit test regression: {test_proc.stderr}"

                measured_loss = (
                    float(loss_evaluator(mutated_file))
                    if callable(loss_evaluator)
                    else self._measure_candidate_loss(mutated_file)
                )
                return True, measured_loss, f"Compile/unit checks passed; measured_loss={measured_loss:.4f}."

            except subprocess.TimeoutExpired:
                return False, float("inf"), "Sandbox validation timed out"
            except Exception as e:
                return False, float("inf"), f"Sandbox execution error: {e}"

    def execute_self_mutation(
        self,
        target_relative_path: str = "config.py",
        target_hyperparameter: str = "fwp_learning_rate_eta",
        baseline_loss: Optional[float] = None,
    ) -> MutationResult:
        """Executes full Path 5 self-editing cycle:

        1. Measure baseline loss on current source.
        2. Evaluate candidate mutations (+5% and -5%) in sandbox.
        3. Permanent Git commit if candidate strictly improves loss.
        """
        target_file = self.workspace_path / target_relative_path
        if baseline_loss is None:
            baseline_loss = self._measure_candidate_loss(target_file) if target_file.exists() else 0.180

        best_candidate: Optional[Tuple[str, str, float, str]] = None
        for direction in (1.05, 0.95):
            mutated_code, desc = self.generate_candidate_mutation(
                target_relative_path=target_relative_path,
                target_hyperparameter=target_hyperparameter,
                direction=direction,
            )
            if not mutated_code:
                continue
            passed, new_loss, logs = self.run_sandbox_validation(target_relative_path, mutated_code)
            if passed and (best_candidate is None or new_loss < best_candidate[2]):
                best_candidate = (mutated_code, desc, new_loss, logs)

        if best_candidate is None:
            return MutationResult(
                applied=False,
                target_module=target_relative_path,
                description="Candidate generation/validation failed",
                baseline_loss=baseline_loss,
                mutated_loss=baseline_loss,
                tests_passed=False,
                telemetry_log="Mutation code generation failed",
            )

        mutated_code, desc, new_loss, logs = best_candidate

        # Check if mutation successfully reduces epistemic loss / improves efficiency
        if passed and new_loss < baseline_loss:
            # Overwrite active source code
            target_file = self.workspace_path / target_relative_path
            target_file.write_text(mutated_code, encoding="utf-8")

            # Persist record in mutations history
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
            log_record = {
                "timestamp": ts,
                "target": target_relative_path,
                "description": desc,
                "baseline_loss": baseline_loss,
                "mutated_loss": new_loss,
                "delta": round(new_loss - baseline_loss, 4),
            }
            (self.history_dir / f"mutation_{ts}.json").write_text(
                json.dumps(log_record, indent=2), encoding="utf-8"
            )

            # Git commit self-upgrade
            commit_sha = None
            if self.git_repo is not None:
                try:
                    self.git_repo.git.add(target_relative_path)
                    self.git_repo.git.add(str(self.history_dir.relative_to(self.workspace_path)))
                    commit = self.git_repo.index.commit(
                        f"[Algorithmic Mutagenesis] Self-upgrade: {desc} (Loss: {new_loss:.4f} < {baseline_loss:.4f})"
                    )
                    commit_sha = commit.hexsha
                except Exception as e:
                    logs += f"\nGit commit warning: {e}"

            return MutationResult(
                applied=True,
                target_module=target_relative_path,
                description=desc,
                baseline_loss=baseline_loss,
                mutated_loss=new_loss,
                tests_passed=True,
                commit_sha=commit_sha,
                telemetry_log=f"Self-mutation verified and committed. {logs}",
            )
        else:
            return MutationResult(
                applied=False,
                target_module=target_relative_path,
                description=desc,
                baseline_loss=baseline_loss,
                mutated_loss=new_loss,
                tests_passed=passed,
                telemetry_log=f"Mutation rejected: loss did not improve ({new_loss} >= {baseline_loss}). Logs: {logs}",
            )
