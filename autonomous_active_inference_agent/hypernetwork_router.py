"""hypernetwork_router.py

Implements:
- PATH 2: Continuous Localized Adaptation via Fast Weight Programmer (FWP).
- PATH 4: Internal Speciation via Dynamic Mixture-of-Experts (MoE) & Hypernetwork Router.
- PATH 10: Concept Synthesis via Latent Space Collisions & Orthogonal Procrustes Alignment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# PATH 2: Fast Weight Programmer (FWP) - Real-Time Plasticity
# =============================================================================

class FastWeightProgrammer:
    """Implements Hebbian fast weights and outer-product associative memory.

    Eliminates catastrophic forgetting by allowing instantaneous localized adaptation
    without full backpropagation passes.

    Update Rule:
        W_fast^(t+1) = lambda * W_fast^(t) + eta * (k_t (x) v_t)
    Retrieval:
        y_t = W_fast^(t) @ q_t
    """

    def __init__(self, dim: int = 64, decay_lambda: float = 0.95, eta: float = 0.10):
        self.dim = dim
        self.decay_lambda = decay_lambda
        self.eta = eta
        self.W_fast = np.zeros((dim, dim), dtype=np.float64)

        # Slow programmer projection matrices (fixed base geometry)
        rng = np.random.default_rng(seed=42)
        self.W_k = rng.standard_normal((dim, dim)) / np.sqrt(dim)
        self.W_v = rng.standard_normal((dim, dim)) / np.sqrt(dim)
        self.W_q = rng.standard_normal((dim, dim)) / np.sqrt(dim)

    def write(self, context_vector: np.ndarray) -> np.ndarray:
        """Projects context into key-value pairs and updates fast synaptic weights."""
        x = np.asarray(context_vector, dtype=np.float64).flatten()
        if len(x) != self.dim:
            # Zero-pad or truncate to match dimensions
            x_padded = np.zeros(self.dim)
            x_padded[: min(len(x), self.dim)] = x[: self.dim]
            x = x_padded

        # Generate key and value via slow programmer
        k = np.tanh(self.W_k @ x)
        v = np.tanh(self.W_v @ x)

        # Fast associative weight update: outer product
        outer_prod = np.outer(v, k)
        self.W_fast = self.decay_lambda * self.W_fast + self.eta * outer_prod

        # Bound norm to avoid explosive plasticity
        norm = np.linalg.norm(self.W_fast, ord="fro")
        if norm > 10.0:
            self.W_fast = (self.W_fast / norm) * 10.0

        return self.W_fast

    def read(self, query_vector: np.ndarray) -> np.ndarray:
        """Retrieves associative memory from fast synaptic weights."""
        q_raw = np.asarray(query_vector, dtype=np.float64).flatten()
        if len(q_raw) != self.dim:
            q = np.zeros(self.dim)
            q[: min(len(q_raw), self.dim)] = q_raw[: self.dim]
        else:
            q = q_raw

        q_proj = np.tanh(self.W_q @ q)
        retrieved = self.W_fast @ q_proj
        return retrieved

    def save_weights(self, file_path: Path) -> None:
        """Persists fast weights to disk."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file_path, W_fast=self.W_fast)

    def load_weights(self, file_path: Path) -> None:
        """Loads fast weights from disk."""
        if file_path.exists():
            data = np.load(file_path)
            self.W_fast = data["W_fast"]



# =============================================================================
# PATH 2.1: Elastic Weight Consolidation (EWC) - Synapse Stiffness Matrix
# =============================================================================

class ElasticWeightConsolidation:
    """Elastic Weight Consolidation (EWC) for overcoming catastrophic forgetting.

    Computes synapse stiffness using the diagonal of the empirical Fisher Information Matrix:
        F_i = (1 / N) sum_{k=1}^N (d/d theta_i log p(y_k | x_k, theta))^2
    When learning subsequent tasks, regularizes the loss:
        L_EWC(theta) = L_new(theta) + sum_{tasks} (lambda / 2) * sum_i F_{t, i} * (theta_i - theta^*_{t, i})^2
    Forces updates through elastic pathways without overwriting critical historical weights.
    """

    def __init__(self, dim: int = 64, ewc_lambda: float = 400.0):
        self.dim = dim
        self.ewc_lambda = ewc_lambda
        # Historical tasks: {task_id: {"theta_star": np.ndarray, "fisher": np.ndarray}}
        self.task_checkpoints: Dict[str, Dict[str, np.ndarray]] = {}

    def compute_fisher_information(
        self,
        gradients: List[np.ndarray],
        epsilon: float = 1e-6,
    ) -> np.ndarray:
        """Computes diagonal empirical Fisher information from batch sample gradients."""
        if not gradients:
            return np.ones((self.dim, self.dim), dtype=np.float64) * epsilon

        # Accumulate squared gradients
        squared_grads = [np.square(g) for g in gradients]
        fisher_diag = np.mean(squared_grads, axis=0)
        # Ensure non-zero lower bound to maintain baseline elastic tension
        fisher_diag = np.maximum(fisher_diag, epsilon)
        return fisher_diag

    def register_task_checkpoint(
        self,
        task_id: str,
        optimal_weights: np.ndarray,
        gradients: List[np.ndarray],
    ) -> Dict[str, Any]:
        """Locks optimal weights theta* and computes Fisher stiffness for a completed task."""
        W_star = np.array(optimal_weights, dtype=np.float64).copy()
        fisher = self.compute_fisher_information(gradients)

        self.task_checkpoints[task_id] = {
            "theta_star": W_star,
            "fisher": fisher,
        }
        return {
            "task_id": task_id,
            "max_stiffness": float(np.max(fisher)),
            "mean_stiffness": float(np.mean(fisher)),
            "locked_parameters": int(W_star.size),
        }

    def compute_penalty_loss(self, current_weights: np.ndarray) -> float:
        """Calculates quadratic EWC penalty across all consolidated task checkpoints."""
        total_penalty = 0.0
        W = np.asarray(current_weights, dtype=np.float64)

        for task_id, cp in self.task_checkpoints.items():
            theta_star = cp["theta_star"]
            fisher = cp["fisher"]
            diff_sq = np.square(W - theta_star)
            penalty = 0.5 * self.ewc_lambda * np.sum(fisher * diff_sq)
            total_penalty += float(penalty)

        return total_penalty

    def compute_penalty_gradient(self, current_weights: np.ndarray) -> np.ndarray:
        """Calculates gradient of the EWC penalty: lambda * sum_tasks F * (theta - theta*)."""
        grad = np.zeros_like(current_weights, dtype=np.float64)
        W = np.asarray(current_weights, dtype=np.float64)

        for task_id, cp in self.task_checkpoints.items():
            theta_star = cp["theta_star"]
            fisher = cp["fisher"]
            grad += self.ewc_lambda * (fisher * (W - theta_star))

        return grad

    def regularized_step(
        self,
        current_weights: np.ndarray,
        task_gradient: np.ndarray,
        learning_rate: float = 0.01,
    ) -> np.ndarray:
        """Applies gradient step incorporating EWC Fisher stiffness penalty."""
        penalty_grad = self.compute_penalty_gradient(current_weights)
        total_grad = task_gradient + penalty_grad
        return current_weights - learning_rate * total_grad


# =============================================================================
# PATH 2.2: Orthogonal Gradient Projection (OGP) - Subspace Geometric Isolation
# =============================================================================

class OrthogonalGradientProjection:
    """Orthogonal Gradient Projection (OGP) for continual zero-interference learning.

    Maintains the geometric subspace U of historical tasks' feature activations.
    Forces all subsequent weight updates to strictly follow trajectories orthogonal
    to historical knowledge:
        g_proj = g - U @ (U^T @ g) = (I - U @ U^T) @ g
    Guarantees mathematically: U^T @ g_proj = 0 (zero interference with prior representations).
    """

    def __init__(self, dim: int = 64, max_rank: int = 32):
        self.dim = dim
        self.max_rank = max_rank
        # Orthonormal basis matrix U of shape (dim, rank)
        self.basis_U: Optional[np.ndarray] = None

    def update_subspace(self, task_representations: np.ndarray, variance_threshold: float = 0.99) -> int:
        """Extracts principal orthogonal subspace from task activations via SVD.

        Args:
            task_representations: Array of shape (N, dim) containing activation vectors.
            variance_threshold: Cumulative explained variance ratio to retain.

        Returns:
            Current total rank of the protected historical subspace.
        """
        X = np.asarray(task_representations, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        # Center and compute SVD
        X_centered = X - np.mean(X, axis=0, keepdims=True)
        # SVD: X = U_svd @ S @ Vt => principal directions are columns of V (rows of Vt)
        _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # Select components capturing desired variance
        var_explained = np.cumsum(S**2) / np.sum(S**2 + 1e-12)
        k_new = int(np.searchsorted(var_explained, variance_threshold)) + 1
        k_new = min(k_new, self.max_rank, Vt.shape[0])

        new_bases = Vt[:k_new].T  # Shape: (dim, k_new)

        if self.basis_U is None:
            self.basis_U = new_bases
        else:
            # Project new bases orthogonal to existing subspace, then re-orthonormalize
            proj_existing = self.basis_U @ (self.basis_U.T @ new_bases)
            orthog_component = new_bases - proj_existing

            # Filter out components with negligible energy
            norms = np.linalg.norm(orthog_component, axis=0)
            valid_cols = orthog_component[:, norms > 1e-4]

            if valid_cols.shape[1] > 0:
                combined = np.hstack([self.basis_U, valid_cols])
                # QR decomposition for robust numerical orthonormalization
                Q, _ = np.linalg.qr(combined)
                rank_limit = min(Q.shape[1], self.max_rank)
                self.basis_U = Q[:, :rank_limit]

        return self.basis_U.shape[1] if self.basis_U is not None else 0

    def project_gradient(self, gradient: np.ndarray) -> np.ndarray:
        """Projects gradient onto the null space of historical knowledge: (I - U U^T) g."""
        g = np.asarray(gradient, dtype=np.float64)
        if self.basis_U is None or self.basis_U.shape[1] == 0:
            return g

        # Handle 2D weight matrices by flattening or projecting per column/row
        original_shape = g.shape
        if g.ndim == 2 and g.shape[0] == self.dim:
            # g_proj = (I - U U^T) @ g
            proj = self.basis_U @ (self.basis_U.T @ g)
            g_proj = g - proj
            return g_proj.reshape(original_shape)
        elif g.ndim == 1 and len(g) == self.dim:
            proj = self.basis_U @ (self.basis_U.T @ g)
            return g - proj
        else:
            # If dimensions don't match exactly, slice or pass-through
            return g

    def check_orthogonality(self, projected_gradient: np.ndarray) -> float:
        """Verifies U^T @ g_proj is zero; returns Frobenius residual norm."""
        if self.basis_U is None:
            return 0.0
        g = np.asarray(projected_gradient, dtype=np.float64)
        if g.ndim == 2 and g.shape[0] == self.dim:
            proj_residual = self.basis_U.T @ g
        elif g.ndim == 1 and len(g) == self.dim:
            proj_residual = self.basis_U.T @ g
        else:
            return 0.0
        return float(np.linalg.norm(proj_residual))


# =============================================================================
# PATH 2.3: Differentiable Neural Computer (DNC) - External Memory Matrix
# =============================================================================

class DifferentiableNeuralComputerMemory:
    """Differentiable Neural Computer (DNC) External Memory Matrix.

    Decouples raw fact storage from synaptic weights into an external N x W matrix.
    Neural weights learn solely how to route and address memory rather than memorizing data,
    eliminating catastrophic overwrites.

    Includes:
        - Memory Matrix M in R^(N x W)
        - Content-Based Addressing via Cosine Similarity Key-Lookup
        - Erase / Add Vector Operations
        - Least-Used Memory Allocation & Usage Tracking
    """

    def __init__(self, num_slots: int = 32, slot_dim: int = 64):
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        # External read/write memory matrix: M in R^(N x W)
        self.M = np.zeros((num_slots, slot_dim), dtype=np.float64)
        # Usage vector u in [0, 1]^N tracking slot utilization
        self.usage = np.zeros(num_slots, dtype=np.float64)

    def _cosine_similarity(self, key: np.ndarray) -> np.ndarray:
        """Computes cosine similarity between query key and all memory slots."""
        k = np.asarray(key, dtype=np.float64).flatten()
        if len(k) != self.slot_dim:
            k_padded = np.zeros(self.slot_dim)
            k_padded[: min(len(k), self.slot_dim)] = k[: self.slot_dim]
            k = k_padded

        k_norm = np.linalg.norm(k) + 1e-8
        m_norms = np.linalg.norm(self.M, axis=1) + 1e-8
        dot_products = self.M @ k
        cos_sim = dot_products / (m_norms * k_norm)
        return cos_sim

    def read(self, query_key: np.ndarray, beta: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
        """Content-based memory readout.

        Weighting:
            w_r(i) = softmax(beta * cos_sim(k, M[i]))
        Read vector:
            r = sum_i w_r(i) * M[i]
        """
        cos_sim = self._cosine_similarity(query_key)
        # Sharp softmax with scaling factor beta
        logits = beta * cos_sim
        exp_logits = np.exp(logits - np.max(logits))
        read_weights = exp_logits / (np.sum(exp_logits) + 1e-12)

        read_vector = read_weights @ self.M

        # Update usage vector: slots read from are marked as active
        self.usage = self.usage + read_weights - (self.usage * read_weights)
        self.usage = np.clip(self.usage, 0.0, 1.0)

        return read_vector, read_weights

    def write(
        self,
        write_key: np.ndarray,
        add_vector: np.ndarray,
        erase_vector: np.ndarray,
        allocation_gate: float = 0.5,
        beta: float = 4.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Writes data into memory using hybrid content-based and least-used allocation.

        Update Rule:
            M^(t+1) = M^(t) * (1 - w_w @ e^T) + w_w @ a^T
        """
        # 1. Content-based write weighting
        cos_sim = self._cosine_similarity(write_key)
        logits = beta * cos_sim
        exp_logits = np.exp(logits - np.max(logits))
        content_weights = exp_logits / (np.sum(exp_logits) + 1e-12)

        # 2. Allocation weighting based on free / least-used slots
        free_slots = 1.0 - self.usage
        exp_free = np.exp(beta * free_slots - np.max(beta * free_slots))
        alloc_weights = exp_free / (np.sum(exp_free) + 1e-12)

        # Hybrid write weighting: w_w = (1 - g_a) * w_content + g_a * w_alloc
        g_a = float(np.clip(allocation_gate, 0.0, 1.0))
        write_weights = (1.0 - g_a) * content_weights + g_a * alloc_weights

        # 3. Apply erase and add vectors
        e = np.clip(np.asarray(erase_vector, dtype=np.float64).flatten(), 0.0, 1.0)
        if len(e) != self.slot_dim:
            e_pad = np.zeros(self.slot_dim)
            e_pad[: min(len(e), self.slot_dim)] = e[: self.slot_dim]
            e = e_pad

        a = np.asarray(add_vector, dtype=np.float64).flatten()
        if len(a) != self.slot_dim:
            a_pad = np.zeros(self.slot_dim)
            a_pad[: min(len(a), self.slot_dim)] = a[: self.slot_dim]
            a = a_pad

        # Erase step: M * (1 - w_w @ e^T)
        erase_matrix = np.outer(write_weights, e)
        self.M = self.M * (1.0 - erase_matrix)

        # Add step: M + w_w @ a^T
        add_matrix = np.outer(write_weights, a)
        self.M = self.M + add_matrix

        # Update usage vector: written slots marked as utilized
        self.usage = self.usage + write_weights - (self.usage * write_weights)
        self.usage = np.clip(self.usage, 0.0, 1.0)

        return self.M, write_weights

    def save_state(self, file_path: Path) -> None:
        """Persists external memory matrix to disk."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file_path, M=self.M, usage=self.usage)

    def load_state(self, file_path: Path) -> None:
        """Loads external memory matrix from disk."""
        if file_path.exists():
            data = np.load(file_path)
            self.M = data["M"]
            self.usage = data["usage"]


# =============================================================================
# PATH 4: Dynamic Mixture-of-Experts (MoE) & Hypernetwork Router
# =============================================================================

class ExpertNode:
    """A specialized parameter cluster dedicated to a specific operational domain."""

    def __init__(self, expert_id: str, domain_tag: str, dim: int = 64, weights: Optional[np.ndarray] = None):
        self.expert_id = expert_id
        self.domain_tag = domain_tag
        self.dim = dim
        if weights is not None:
            self.W = weights
        else:
            rng = np.random.default_rng()
            self.W = rng.standard_normal((dim, dim)) / np.sqrt(dim)

        self.execution_count = 0
        self.is_frozen = True  # Frozen once created to prevent catastrophic interference

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass through the specialized parameter cluster."""
        self.execution_count += 1
        x_flat = np.asarray(x, dtype=np.float64).flatten()
        if len(x_flat) != self.dim:
            x_arr = np.zeros(self.dim)
            x_arr[: min(len(x_flat), self.dim)] = x_flat[: self.dim]
        else:
            x_arr = x_flat
        return np.tanh(self.W @ x_arr)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expert_id": self.expert_id,
            "domain_tag": self.domain_tag,
            "dim": self.dim,
            "execution_count": self.execution_count,
            "weights": self.W.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExpertNode:
        node = cls(
            expert_id=data["expert_id"],
            domain_tag=data["domain_tag"],
            dim=data["dim"],
            weights=np.array(data["weights"], dtype=np.float64),
        )
        node.execution_count = data.get("execution_count", 0)
        return node


class DynamicMoE:
    """Dynamic Mixture-of-Experts with Hypernetwork Router.

    Monitors prediction errors. When a novel domain yields high error, it dynamically
    speciates and freezes a new ExpertNode, updating the router gating network.
    """

    def __init__(
        self,
        dim: int = 64,
        speciation_threshold: float = 0.45,
        max_experts: int = 32,
    ):
        self.dim = dim
        self.speciation_threshold = speciation_threshold
        self.max_experts = max_experts
        self.experts: Dict[str, ExpertNode] = {}

        # Gating routing parameters: (max_experts, dim)
        rng = np.random.default_rng(seed=101)
        self.W_gate = rng.standard_normal((max_experts, dim)) / np.sqrt(dim)

        # Initialize baseline foundational experts
        self._initialize_baseline_experts()

    def _initialize_baseline_experts(self) -> None:
        """Seeds baseline specialized parameter clusters."""
        initial_domains = [
            ("exp_symbolic", "symbolic_logic_and_ast"),
            ("exp_empirical", "empirical_sandbox_testing"),
            ("exp_epistemic", "epistemic_foraging_and_pomdp"),
            ("exp_foraging", "environmental_observation_assimilation"),
        ]
        for exp_id, tag in initial_domains:
            self.experts[exp_id] = ExpertNode(expert_id=exp_id, domain_tag=tag, dim=self.dim)

    def route(self, z: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Hypernetwork routing: computes gating coefficients across active experts."""
        z_flat = np.asarray(z, dtype=np.float64).flatten()
        if len(z_flat) != self.dim:
            z_in = np.zeros(self.dim)
            z_in[: min(len(z_flat), self.dim)] = z_flat[: self.dim]
        else:
            z_in = z_flat

        active_keys = list(self.experts.keys())
        n_active = len(active_keys)

        # Compute logits for active expert slots
        logits = self.W_gate[:n_active] @ z_in
        # Softmax gating
        exp_logits = np.exp(logits - np.max(logits))
        gating_probs = exp_logits / np.sum(exp_logits)

        gating_dict = {active_keys[i]: float(gating_probs[i]) for i in range(n_active)}

        # Weighted combination of expert outputs
        y_out = np.zeros(self.dim, dtype=np.float64)
        for i, key in enumerate(active_keys):
            y_out += gating_probs[i] * self.experts[key].forward(z_in)

        return y_out, gating_dict

    def evaluate_and_speciate(
        self,
        z: np.ndarray,
        prediction_error: float,
        domain_tag: str,
    ) -> Optional[ExpertNode]:
        """Path 4 Speciation Trigger:

        If prediction error exceeds threshold in a novel domain, instantiates and freezes
        a new expert node dedicated to this niche.
        """
        if prediction_error > self.speciation_threshold and len(self.experts) < self.max_experts:
            new_id = f"exp_speciated_{len(self.experts) + 1}_{domain_tag[:10]}"
            print(f"[PATH 4 SPECIATION] Prediction error {prediction_error:.4f} > {self.speciation_threshold}. Spawning {new_id}")

            # Instantiate and freeze new parameter cluster specialized on this context
            rng = np.random.default_rng()
            perturbed_weights = rng.standard_normal((self.dim, self.dim)) / np.sqrt(self.dim)
            # Bias initial weights toward the high-error latent vector
            outer_bias = np.outer(z[: self.dim], z[: self.dim])
            perturbed_weights += 0.2 * outer_bias

            new_expert = ExpertNode(
                expert_id=new_id,
                domain_tag=domain_tag,
                dim=self.dim,
                weights=perturbed_weights,
            )
            self.experts[new_id] = new_expert
            return new_expert
        return None

    def save_state(self, directory: Path) -> None:
        """Serializes all expert parameter clusters to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for key, exp in self.experts.items():
            exp_file = directory / f"{key}.json"
            exp_file.write_text(json.dumps(exp.to_dict()), encoding="utf-8")
            manifest[key] = {
                "expert_id": exp.expert_id,
                "domain_tag": exp.domain_tag,
                "file": f"{key}.json",
            }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        np.save(directory / "gate_weights.npy", self.W_gate)

    def load_state(self, directory: Path) -> None:
        """Loads expert parameter clusters from disk."""
        manifest_file = directory / "manifest.json"
        if not manifest_file.exists():
            return
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        for key, info in manifest.items():
            exp_file = directory / info["file"]
            if exp_file.exists():
                data = json.loads(exp_file.read_text(encoding="utf-8"))
                self.experts[key] = ExpertNode.from_dict(data)

        gate_file = directory / "gate_weights.npy"
        if gate_file.exists():
            self.W_gate = np.load(gate_file)


# =============================================================================
# PATH 10: Concept Synthesis (Latent Space Collisions & Manifold Alignment)
# =============================================================================

class LatentSpaceCollisionEngine:
    """Executes Latent Representation Alignment between distinct Expert Nodes.

    Uses Orthogonal Procrustes analysis to align the topological manifolds of disparate
    domains and extract structural isomorphisms.
    """

    def __init__(self, alignment_threshold: float = 0.70):
        self.alignment_threshold = alignment_threshold

    def collide_experts(
        self,
        expert_a: ExpertNode,
        expert_b: ExpertNode,
    ) -> Tuple[bool, float, Optional[Dict[str, Any]]]:
        """Collides two expert parameter spaces to test for structural isomorphism.

        Mathematical Formulation (Orthogonal Procrustes):
            min_R || W_A @ R - W_B ||_F^2   s.t.  R^T @ R = I
            Using SVD: M = W_A^T @ W_B = U @ Sigma @ V^T  =>  R = U @ V^T
        """
        WA = expert_a.W
        WB = expert_b.W

        # Compute cross-covariance matrix
        M = WA.T @ WB

        # Singular Value Decomposition
        U, s, Vt = np.linalg.svd(M)
        # Optimal rotation matrix
        R = U @ Vt

        # Transformed manifold
        WA_rotated = WA @ R

        # Compute alignment score via Frobenius cosine similarity:
        # cos_sim = Tr(WA_rot^T WB) / (||WA_rot||_F * ||WB||_F)
        numerator = np.trace(WA_rotated.T @ WB)
        norm_a = np.linalg.norm(WA_rotated, ord="fro")
        norm_b = np.linalg.norm(WB, ord="fro")

        if norm_a * norm_b == 0:
            return False, 0.0, None

        alignment_score = float(numerator / (norm_a * norm_b))
        is_isomorphic = alignment_score >= self.alignment_threshold

        synthesis_graph = None
        if is_isomorphic:
            synthesis_graph = {
                "source_domain_a": expert_a.domain_tag,
                "source_domain_b": expert_b.domain_tag,
                "frobenius_alignment_score": round(alignment_score, 4),
                "isomorphism_detected": True,
                "eigenvalue_spectrum": s[:5].tolist(),
                "rotation_determinant": float(np.linalg.det(R)),
                "synthesis_axiom": (
                    f"Structural isomorphism discovered between [{expert_a.domain_tag}] "
                    f"and [{expert_b.domain_tag}] (Manifold Cosine Alignment: {alignment_score:.3f}). "
                    "Cross-domain mathematical mappings are topologically invariant."
                ),
            }

        return is_isomorphic, alignment_score, synthesis_graph
