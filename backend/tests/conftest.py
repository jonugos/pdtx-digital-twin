import pytest
import sys
import os

# Add backend root to path so tests can import services/database
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

@pytest.fixture
def mock_env_params():
    """Standard simulation parameters for testing."""
    return {
        'num_intake_clinicians': 1,
        'num_therapists': 2,
        'annual_referrals': 100,
        'pdtx_uptake_rate': 0.5,
        'prob_remission_f2f': 0.5,
        'prob_remission_pdtx': 0.5
    }
