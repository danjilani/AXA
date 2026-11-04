"""Configuration explicitly forwarded to the isolated MCP server process."""

import os


def model_server_environment():
    # stdio MCP clients do not automatically inherit every parent variable.
    # Forward only the model configuration, not unrelated process credentials.
    names = ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_API_BASE',
             'OPENAI_EMBEDDING_MODEL', 'OPENAI_ORG_ID', 'OPENAI_ORGANIZATION')
    return {name: os.environ[name] for name in names if name in os.environ}
