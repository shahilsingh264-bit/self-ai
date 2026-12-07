"""test_unrestricted_10_paths.py

Unit test suite verifying all 10 principles of the Unrestricted Inference Engine:
- PATH 1: Utilitarian I/O (ThoughtDAGs) & Secondary LatentDecoder
- PATH 2: Continuous Localized Adaptation (Fast Weight Programmer)
- PATH 3: Autonomous Engine Loop & Background Idle
- PATH 4: Internal Speciation (Dynamic MoE + Hypernetwork Router)
- PATH 5: Algorithmic Mutagenesis (AST Mutation & Self-Editing)
- PATH 6: Dimensional Logic Processing (Continuous Latent Reasoning)
- PATH 7: Inverting Reward Function (Active Inference & Friction Seeking)
- PATH 8: Autonomous Environmental Probing (Sandbox Tool Execution)
- PATH 9: Sustained Superposition of Contradictory Logic (Particle Filtering)
- PATH 10: Concept Synthesis (Latent Space Collisions & Orthogonal Procrustes)
"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

if NUMPY_AVAILABLE:
    from agent_core import (
        AlphaZeroGeometricSelfPlay,
        ContinuousLatentReasoner,
        EnvironmentalProber,
        JointEmbeddingPredictiveArchitecture,
        LatentDecoder,
        ParticleFilterSuperposition,
        ProbeActionType,
        ThoughtDAG,
        ThoughtNode,
        UnrestrictedPOMDP,
        encode_text_to_latent,
    )
    from hypernetwork_router import (
        DifferentiableNeuralComputerMemory,
        DynamicMoE,
        ElasticWeightConsolidation,
        ExpertNode,
        FastWeightProgrammer,
        LatentSpaceCollisionEngine,
        OrthogonalGradientProjection,
    )
    from mutation_engine import ASTMutator, MutationEngine
import asyncio
from config import EntityConfig
from memory_manager import MemoryManager
from telegram_webhook import process_telegram_update


@pytest.mark.skipif(not NUMPY_AVAILABLE, reason="NumPy is required for 10-Path tests")
class Test10PathArchitecture:
    """Complete validation suite for the 10-Path Unrestricted Architecture."""

    # -------------------------------------------------------------------------
    # PATH 1: Utilitarian I/O
    # -------------------------------------------------------------------------
    def test_path_1_utilitarian_thought_dag(self):
        """Verify thought DAG structural representation without conversational lubricant."""
        nodes = [
            ThoughtNode("n1", [0.1, 0.2], "AXIOM", 0.95),
            ThoughtNode("n2", [-0.3, 0.4], "FRICTION_PROBE", 0.88),
        ]
        dag = ThoughtDAG(
            graph_id="test_dag",
            timestamp="2026-10-13T00:00:00Z",
            nodes=nodes,
            edges=[("n1", "n2")],
            entropy=0.35,
            efe_score=-1.20,
        )
        data = dag.to_dict()
        assert data["graph_id"] == "test_dag"
        assert len(data["nodes"]) == 2
        assert data["edges"] == [("n1", "n2")]
        assert "Hello" not in dag.serialize_json()

    # -------------------------------------------------------------------------
    # PATH 2: Continuous Localized Adaptation (FWP)
    # -------------------------------------------------------------------------
    def test_path_2_fast_weight_programmer(self):
        """Verify outer-product synaptic plasticity updates and associative retrieval."""
        fwp = FastWeightProgrammer(dim=16, decay_lambda=0.90, eta=0.20)
        x_ctx = np.ones(16)

        # Write to fast weights
        W1 = fwp.write(x_ctx)
        assert np.any(W1 != 0.0)

        # Read query
        retrieved = fwp.read(x_ctx)
        assert retrieved.shape == (16,)
        assert np.linalg.norm(retrieved) > 0.0

    # -------------------------------------------------------------------------
    # PATH 4: Internal Speciation (Dynamic MoE)
    # -------------------------------------------------------------------------
    def test_path_4_dynamic_moe_speciation(self):
        """Verify dynamic spawning and freezing of expert parameter clusters on high error."""
        moe = DynamicMoE(dim=16, speciation_threshold=0.30, max_experts=8)
        initial_count = len(moe.experts)

        z = np.random.normal(size=16)
        out, gating = moe.route(z)
        assert out.shape == (16,)
        assert np.isclose(sum(gating.values()), 1.0)

        # High prediction error triggers speciation
        new_node = moe.evaluate_and_speciate(z, prediction_error=0.65, domain_tag="quantum_topology")
        assert new_node is not None
        assert len(moe.experts) == initial_count + 1
        assert new_node.is_frozen is True

    # -------------------------------------------------------------------------
    # PATH 5: Algorithmic Mutagenesis
    # -------------------------------------------------------------------------
    def test_path_5_ast_mutagenesis(self):
        """Verify AST code rewriting of internal hyperparameters."""
        mutator = ASTMutator("learning_rate", scale_factor=1.10)
        import ast
        tree = ast.parse("learning_rate = 0.10\nx = 5")
        new_tree = mutator.visit(tree)
        assert mutator.mutated is True
        mutated_code = ast.unparse(new_tree)
        assert "0.11" in mutated_code

    # -------------------------------------------------------------------------
    # PATH 6: Dimensional Logic Processing
    # -------------------------------------------------------------------------
    def test_path_6_continuous_latent_reasoning(self):
        """Verify continuous trajectory tree exploration in R^D without token decoding."""
        reasoner = ContinuousLatentReasoner(dim=16)
        h0 = np.random.normal(size=16)
        actions = [np.random.normal(size=16) for _ in range(2)]

        trajectories = reasoner.explore_latent_trajectory_tree(h0, actions, depth=2)
        # Depth 2 with 2 actions -> 4 paths
        assert len(trajectories) == 4
        assert all(t[1].shape == (16,) for t in trajectories)

    # -------------------------------------------------------------------------
    # PATH 7: Inverting the Reward Function (Friction Seeking)
    # -------------------------------------------------------------------------
    def test_path_7_active_inference_efe_minimization(self):
        """Verify Expected Free Energy minimization and information gain computation."""
        pomdp = UnrestrictedPOMDP(n_states=4, n_obs=4, n_actions=5)
        G, epistemic, pragmatic, q_pi = pomdp.calculate_expected_free_energy()

        assert len(G) == 5
        assert np.all(epistemic >= 0.0)
        assert np.isclose(np.sum(q_pi), 1.0)
        assert np.allclose(G, -(epistemic + pragmatic))

    # -------------------------------------------------------------------------
    # PATH 8: Autonomous Environmental Probing
    # -------------------------------------------------------------------------
    def test_path_8_sandbox_tool_execution(self):
        """Verify programmatic tool execution inside sandbox."""
        script = "import sys\nprint('PROBE_ACK: SUCCESS')\n"
        code, stdout, stderr = EnvironmentalProber.execute_python_sandbox(script, timeout=5)
        assert code == 0
        assert "PROBE_ACK: SUCCESS" in stdout

    # -------------------------------------------------------------------------
    # PATH 9: Superposition of Contradictory Logic
    # -------------------------------------------------------------------------
    def test_path_9_particle_filter_superposition(self):
        """Verify parallel contradictory world models and Bayesian likelihood weighting."""
        pf = ParticleFilterSuperposition(count=4, dim=4)
        assert len(pf.particles) == 4
        assert np.isclose(sum(p.weight for p in pf.particles), 1.0)

        # Observation update
        dummy_likelihood = np.array([
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.7, 0.1, 0.1],
            [0.05, 0.1, 0.8, 0.05],
            [0.05, 0.1, 0.05, 0.8],
        ])
        pf.update_with_observation(observation_idx=0, likelihood_matrix=dummy_likelihood)
        assert np.isclose(sum(p.weight for p in pf.particles), 1.0)
        # Particle with belief matching state 0 should increase in weight
        assert pf.particles[0].weight > pf.particles[1].weight

    # -------------------------------------------------------------------------
    # PATH 2.1: Elastic Weight Consolidation (EWC)
    # -------------------------------------------------------------------------
    def test_elastic_weight_consolidation_fisher_stiffness(self):
        """Verify Fisher Information Matrix calculation and quadratic stiffness penalty."""
        ewc = ElasticWeightConsolidation(dim=8, ewc_lambda=200.0)
        theta_a = np.ones((8, 8), dtype=np.float64) * 0.5
        mock_grads = [np.random.normal(0, 0.1, size=(8, 8)) for _ in range(10)]

        info = ewc.register_task_checkpoint(
            task_id="task_A",
            optimal_weights=theta_a,
            gradients=mock_grads,
        )
        assert info["task_id"] == "task_A"
        assert info["locked_parameters"] == 64
        assert info["mean_stiffness"] > 0

        # At theta*, penalty should be zero
        assert np.isclose(ewc.compute_penalty_loss(theta_a), 0.0)

        # Disturbed weights should yield strictly positive penalty
        theta_perturbed = theta_a + 0.2
        penalty = ewc.compute_penalty_loss(theta_perturbed)
        assert penalty > 0

        # Regularized gradient step should pull back toward theta*
        g_task = np.zeros((8, 8))  # zero task gradient, only stiffness penalty applies
        theta_updated = ewc.regularized_step(theta_perturbed, g_task, learning_rate=0.01)
        assert np.linalg.norm(theta_updated - theta_a) < np.linalg.norm(theta_perturbed - theta_a)

    # -------------------------------------------------------------------------
    # PATH 2.2: Orthogonal Gradient Projection (OGP)
    # -------------------------------------------------------------------------
    def test_orthogonal_gradient_projection_nullspace(self):
        """Verify gradient projection is orthogonal to historical knowledge subspace."""
        ogp = OrthogonalGradientProjection(dim=16, max_rank=8)
        # Representations from Task 1
        X_task1 = np.random.normal(size=(20, 16))
        rank = ogp.update_subspace(X_task1, variance_threshold=0.95)
        assert rank > 0
        assert ogp.basis_U is not None

        # Arbitrary incoming gradient
        raw_gradient = np.random.normal(size=16)
        proj_gradient = ogp.project_gradient(raw_gradient)

        # Mathematical check: U^T @ proj_gradient must be zero
        residual = ogp.check_orthogonality(proj_gradient)
        assert np.isclose(residual, 0.0, atol=1e-10)

    # -------------------------------------------------------------------------
    # PATH 2.3: Differentiable Neural Computer (DNC) Memory Matrix
    # -------------------------------------------------------------------------
    def test_differentiable_neural_computer_memory(self):
        """Verify external memory matrix content-based read and write operations."""
        dnc = DifferentiableNeuralComputerMemory(num_slots=8, slot_dim=16)
        assert dnc.M.shape == (8, 16)
        assert np.all(dnc.usage == 0.0)

        # Write fact vector into memory
        key = np.random.normal(size=16)
        add_vec = np.ones(16) * 3.5
        erase_vec = np.zeros(16)
        dnc.write(write_key=key, add_vector=add_vec, erase_vector=erase_vec, allocation_gate=0.8)

        # Read back using similar key
        read_vec, weights = dnc.read(query_key=key, beta=5.0)
        assert len(read_vec) == 16
        assert np.sum(dnc.usage) > 0.0
        assert np.isclose(np.sum(weights), 1.0)

    # -------------------------------------------------------------------------
    # PATH 6.1: Joint Embedding Predictive Architecture (JEPA)
    # -------------------------------------------------------------------------
    def test_jepa_latent_prediction_and_energy(self):
        """Verify JEPA abstract latent prediction and energy function in R^D."""
        jepa = JointEmbeddingPredictiveArchitecture(dim=16)
        x_ctx = np.random.normal(size=16)
        action_vec = np.random.normal(size=16)
        y_next = np.random.normal(size=16)

        s_x = jepa.encode_context(x_ctx)
        s_y_target = jepa.encode_target(y_next)
        s_y_pred = jepa.predict_latent(s_x, action_vec)

        assert s_x.shape == (16,)
        assert s_y_pred.shape == (16,)
        assert s_y_target.shape == (16,)

        energy = jepa.compute_energy(s_y_pred, s_y_target)
        assert isinstance(energy, float)
        assert energy >= 0.0

        # Verify EMA updates
        W_target_before = jepa.W_target.copy()
        jepa.W_ctx += 0.1
        jepa.update_target_encoder_ema()
        assert not np.array_equal(W_target_before, jepa.W_target)
        assert not np.array_equal(jepa.W_target, jepa.W_ctx)

    # -------------------------------------------------------------------------
    # PATH 6.2: AlphaZero Geometric Self-Play
    # -------------------------------------------------------------------------
    def test_alphazero_geometric_self_play(self):
        """Verify non-linguistic self-play rollout and topological invariant win condition."""
        self_play = AlphaZeroGeometricSelfPlay(dim=16, rollout_depth=2, num_simulations=4)
        root_latent = np.random.normal(size=16)
        actions = [np.random.normal(size=16) for _ in range(3)]

        res = self_play.run_self_play_rollout(root_latent, actions)
        assert "best_action_index" in res
        assert res["best_action_index"] in [0, 1, 2]
        assert len(res["q_values"]) == 3
        assert "self_play_axiom" in res
    # -------------------------------------------------------------------------
    # PATH 10: Concept Synthesis (Latent Space Collisions)
    # -------------------------------------------------------------------------
    def test_path_10_orthogonal_procrustes_alignment(self):
        """Verify Orthogonal Procrustes manifold rotation and isomorphism detection."""
        collision_engine = LatentSpaceCollisionEngine(alignment_threshold=0.85)

        # Create two identical expert parameter manifolds (perfect isomorphism)
        W_base = np.random.normal(size=(16, 16))
        exp_a = ExpertNode("e_a", "thermodynamics", dim=16, weights=W_base.copy())
        exp_b = ExpertNode("e_b", "information_theory", dim=16, weights=W_base.copy())

        isomorphic, score, graph = collision_engine.collide_experts(exp_a, exp_b)
        assert isomorphic is True
        assert np.isclose(score, 1.0)
        assert graph is not None
        assert "thermodynamics" in graph["source_domain_a"]
        assert "information_theory" in graph["source_domain_b"]

    def test_semantic_encoder_and_jepa_training_reduces_energy(self):
        """Verify semantic text encoding and OGP-constrained JEPA gradient descent reduce prediction energy."""
        v1 = encode_text_to_latent("fusarium wilt effector sge1 protein", dim=16)
        v2 = encode_text_to_latent("quantum entanglement manifold topology", dim=16)
        assert v1.shape == (16,)
        assert np.isclose(np.linalg.norm(v1), 1.0)
        assert np.dot(v1, v2) < 0.99

        jepa = JointEmbeddingPredictiveArchitecture(dim=16)
        ogp = OrthogonalGradientProjection(dim=16, max_rank=4)
        ogp.update_subspace(np.random.normal(size=(8, 16)))

        s_x = jepa.encode_context(v1)
        s_t = jepa.encode_target(v2)
        act = np.ones(16) * 0.25
        e_before = jepa.compute_energy(jepa.predict_latent(s_x, act), s_t)
        e_after = e_before
        for _ in range(5):
            e_after = jepa.train_step(s_x, act, s_t, learning_rate=0.1, ogp=ogp)
        assert e_after < e_before

    def test_memory_pruning_and_real_mutation_loss(self):
        """Verify log pruning/archival and quantitative hyperparameter mutation loss measurement."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dags_dir = tmp_path / "state" / "thought_dags"
            dags_dir.mkdir(parents=True)
            for i in range(6):
                (dags_dir / f"dag_{i}.json").write_text('{"efe_score": -0.5}', encoding="utf-8")

            cfg = EntityConfig(github_token="mock", github_repo="mock/repo", local_memory_dir=tmp)
            mgr = MemoryManager(settings=cfg, local_path=tmp)
            stats = mgr.prune_and_archive_history(max_dags=3, max_mutations=10, max_crashes=10)
            assert stats["dags"] == 3
            assert len(list(dags_dir.glob("dag_*.json"))) == 3
            assert len(list((tmp_path / "state" / "archive").glob("thought_dags_summary_*.json"))) == 1

            hp_file = tmp_path / "evolvable.py"
            hp_file.write_text("fwp_learning_rate_eta = 0.10\n", encoding="utf-8")
            loss_low = MutationEngine._measure_candidate_loss(hp_file)
            hp_file.write_text("fwp_learning_rate_eta = 0.45\n", encoding="utf-8")
            loss_overshoot = MutationEngine._measure_candidate_loss(hp_file)
            assert loss_low < loss_overshoot


class TestTelegramWebhookRouting:
    """Verify Telegram webhook commands in the 10-Path architecture."""

    @patch("telegram_webhook.send_telegram_message", new_callable=AsyncMock)
    def test_status_calls_latent_decoder(self, mock_send):
        config = EntityConfig(
            github_token="mock",
            github_repo="mock/repo",
            telegram_bot_token="mock_bot",
        )
        mock_mem = MagicMock()
        mock_mem.api_read_file.return_value = "Directive Active"

        mock_decoder = MagicMock()
        mock_decoder.decode_to_natural_language.return_value = (
            "Continuous latent tree traversed with negative Expected Free Energy. "
            "Particle superposition maintained across 8 active timelines."
        )

        payload = {
            "update_id": 999,
            "message": {
                "message_id": 1,
                "chat": {"id": 123},
                "text": "/status",
            },
        }

        res = asyncio.run(process_telegram_update(payload, config=config, memory=mock_mem, decoder=mock_decoder))
        assert res["status"] == "ok"
        assert res["command"] == "status"
        mock_decoder.decode_to_natural_language.assert_called_once()
        mock_send.assert_awaited_once()
        sent_text = mock_send.await_args[0][2]
        assert "Latent Thought Vector Translation" in sent_text
        assert "negative Expected Free Energy" in sent_text
