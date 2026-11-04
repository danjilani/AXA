from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.mcp_utils import model_server_environment


def test_mcp_forwards_local_model_settings_without_unrelated_credentials(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'local-placeholder')
    monkeypatch.setenv('OPENAI_BASE_URL', 'http://localhost:11434/v1')
    monkeypatch.setenv('OPENAI_EMBEDDING_MODEL', 'local-embeddings')
    monkeypatch.setenv('UNRELATED_SERVICE_PASSWORD', 'must-not-be-forwarded')
    forwarded = model_server_environment()
    assert forwarded['OPENAI_API_KEY'] == 'local-placeholder'
    assert forwarded['OPENAI_BASE_URL'] == 'http://localhost:11434/v1'
    assert forwarded['OPENAI_EMBEDDING_MODEL'] == 'local-embeddings'
    assert 'UNRELATED_SERVICE_PASSWORD' not in forwarded
