"""Keep offline tests independent of a developer's real preference memory."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def scripted_critic_audit(monkeypatch):
    """Unit-test double for the audit collaborator in older control-flow cases.

    Real sentence selection, verification, and graph correction routing are
    exercised separately in test_sentence_verification.py.
    """
    from utils import critic_utils
    async def audit(posts, passages, model):
        return {'posts': [{'post_number': i, 'claims': [],
                           'no_factual_claims_reason': 'Isolated control-flow test double.'}
                          for i, _ in enumerate(posts, 1)],
                'major_contradictions': 0, 'unsupported_claims': 0,
                'verification_version': 'scripted-test-double'}
    monkeypatch.setattr(critic_utils, 'audit_thread', audit)


def pytest_addoption(parser):
    parser.addoption('--axa-peptic-state', default=None,
                     help='Actual PEPTIC state.json or result folder to grade in final case 18.')
    parser.addoption('--axa-live-verifier', action='store_true', default=False,
                     help='Use local Ollama for the adversarial verification in final case 17.')
    parser.addoption('--axa-eval-model', default='axa-local', help='Ollama model for opt-in live verification.')


@pytest.fixture(autouse=True)
def isolated_preference_memory(monkeypatch):
    import AXA
    with TemporaryDirectory(prefix='.preference-test-', dir=Path(__file__).parent / 'tests') as directory:
        monkeypatch.setattr(AXA, 'DEFAULT_MEMORY_PATH', Path(directory) / 'preferences.db')
        yield
