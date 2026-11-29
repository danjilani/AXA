"""Separate transport budgets without any real model requests."""
import pytest
from langchain_openai import ChatOpenAI

import AXA
import AXA_compare
import run_local_trial
from utils.query_utils import critic_client


def test_critic_transport_timeout_does_not_change_writer():
    writer = ChatOpenAI(model='local-test', api_key='ollama',
                        base_url='http://localhost:11434/v1', timeout=300,
                        temperature=0, max_retries=0)
    critic = critic_client(writer)
    assert critic is not writer
    assert writer.request_timeout == 300 and writer.root_client.timeout == 300
    assert critic.request_timeout == 1200 and critic.root_client.timeout == 1200
    assert critic.root_async_client.timeout == 1200
    assert critic.model_name == writer.model_name
    assert critic.openai_api_base == writer.openai_api_base
    assert critic.max_retries == 0
    assert critic_client(writer, 1800).root_async_client.timeout == 1800
    with pytest.raises(ValueError, match='positive'):
        critic_client(writer, 0)


def test_all_entrypoints_expose_separate_critic_budget():
    for parser, required in [(AXA.build_arg_parser(), []),
                             (AXA_compare.build_parser(), ['--output', 'unused']),
                             (run_local_trial.build_arg_parser(), ['--output', 'unused'])]:
        assert parser.parse_args(required).critic_timeout == 1200
        assert parser.parse_args([*required, '--critic-timeout', '1800']).critic_timeout == 1800
