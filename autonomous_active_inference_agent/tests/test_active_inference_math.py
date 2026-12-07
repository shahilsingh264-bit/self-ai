"""test_active_inference_math.py

Unit tests verifying POMDP matrix construction, normalization properties,
variational state inference, Expected Free Energy (EFE) minimization,
and epistemic foraging mathematics.
"""

import sys
from pathlib import Path
import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

if NUMPY_AVAILABLE:
    from agent_core import (
        AgentAction,
        AttentionFocus,
        DirectiveStatus,
        EvidenceSignal,
        HypothesisState,
        ActiveInferenceEngine,
        build_pomdp_matrices,
        execute_in_sandbox,
    )


@pytest.mark.skipif(not NUMPY_AVAILABLE, reason="NumPy is required for Active Inference tests")
class TestActiveInferenceMath:
    """Test suite for Active Inference POMDP matrices and free energy mathematics."""

    def test_pomdp_matrix_dimensions(self):
        """Verify POMDP tensors conform strictly to specified factor and modality dimensions."""
        A, B, C, D = build_pomdp_matrices()

        # Modality 0 (EvidenceSignal): 4 observations, 4 hypothesis states, 4 attention states
        assert A[0].shape == (4, 4, 4)
        # Modality 1 (DirectiveStatus): 3 observations, 4 hypothesis states, 4 attention states
        assert A[1].shape == (3, 4, 4)

        # Factor 0 (HypothesisState): 4 next states, 4 curr states, 4 actions
        assert B[0].shape == (4, 4, 4)
        # Factor 1 (AttentionFocus): 4 next states, 4 curr states, 4 actions
        assert B[1].shape == (4, 4, 4)

        # Preferences
        assert C[0].shape == (4,)
        assert C[1].shape == (3,)

        # Priors
        assert D[0].shape == (4,)
        assert D[1].shape == (4,)

    def test_matrix_probability_normalization(self):
        """Verify all conditional distributions and priors sum to 1.0 (valid probability measures)."""
        A, B, C, D = build_pomdp_matrices()

        # A matrices: columns sum to 1.0 along observation axis 0
        assert np.allclose(A[0].sum(axis=0), 1.0)
        assert np.allclose(A[1].sum(axis=0), 1.0)

        # B matrices: columns sum to 1.0 along next-state axis 0
        assert np.allclose(B[0].sum(axis=0), 1.0)
        assert np.allclose(B[1].sum(axis=0), 1.0)

        # D priors: sum to 1.0
        assert np.isclose(D[0].sum(), 1.0)
        assert np.isclose(D[1].sum(), 1.0)

    def test_variational_state_inference(self):
        """Verify state inference minimizes Variational Free Energy and updates posterior beliefs."""
        A, B, C, D = build_pomdp_matrices()
        engine = ActiveInferenceEngine(A, B, C, D)

        # Observe confirmatory evidence and directive aligned
        obs = (int(EvidenceSignal.CONFIRMATORY_EVIDENCE), int(DirectiveStatus.DIRECTIVE_ALIGNED))
        qs = engine.infer_states(obs)

        assert len(qs) == 2
        assert np.isclose(qs[0].sum(), 1.0)
        assert np.isclose(qs[1].sum(), 1.0)

        # Corroborated evidence should increase posterior belief in SUPPORTED state
        assert qs[0][HypothesisState.SUPPORTED] > qs[0][HypothesisState.UNEXPLORED]
        assert qs[1][AttentionFocus.DIRECTIVE_STEERING] > qs[1][AttentionFocus.THEORETICAL_SYNTHESIS]

    def test_expected_free_energy_decomposition(self):
        """Verify Expected Free Energy (EFE) decomposes into Epistemic Value and Pragmatic Value."""
        A, B, C, D = build_pomdp_matrices()
        engine = ActiveInferenceEngine(A, B, C, D)

        G, epistemic, pragmatic, q_action = engine.calculate_expected_free_energy()

        assert len(G) == len(AgentAction)
        assert len(epistemic) == len(AgentAction)
        assert len(pragmatic) == len(AgentAction)
        assert len(q_action) == len(AgentAction)

        # Epistemic value (mutual information / information gain) is non-negative
        assert np.all(epistemic >= -1e-6)

        # Policy posterior sums to 1.0
        assert np.isclose(q_action.sum(), 1.0)

        # EFE definition: G = -(Epistemic + Pragmatic)
        expected_G = -(epistemic + pragmatic)
        assert np.allclose(G, expected_G)

    def test_sandbox_execution(self):
        """Verify that Python code runs in the isolated sandbox and captures output."""
        code = "import math\nprint(f'MATH_TEST: {math.sqrt(16)}')\n"
        code_result, stdout, stderr = execute_in_sandbox(code, timeout_seconds=5)

        assert code_result == 0
        assert "MATH_TEST: 4.0" in stdout
        assert stderr == ""
