"""Catch obvious truncation while retaining runtime length validation."""

from pathlib import Path
import sys

from pydantic import ValidationError
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from AXA import ThreadPost
from utils.post_utils import post_boundary_problems


@pytest.mark.parametrize('text', [
    'The difference did not reach the significance',
    'The sequence ended with H2',
    'The study aimed to conduct a **[',
    'Stay tuned for further',
    'The study found a difference (P=.04.',
    'This was **important.',
    'An unfinished `example.',
    'But there is more...',
    'The findings continue…',
])
def test_fragments_and_dangling_formatting_are_rejected(text):
    assert post_boundary_problems(text)


@pytest.mark.parametrize('text', [
    'The study measured mortality.',
    'What did the study find?',
    'The difference was uncertain (P=.054).',
    'The result was described as "uncertain."',
    'The study measured mortality. #Trial',
    'The study measured mortality. #Trial #ICU',
    'The study measured mortality. https://example.org/paper',
    'The study measured mortality. https://example.org/paper #Trial',
    'The **primary** result was uncertain.',
])
def test_complete_posts_are_accepted(text):
    assert post_boundary_problems(text) == []


def test_decoder_schema_does_not_cut_strings_but_runtime_still_enforces_280():
    assert 'maxLength' not in ThreadPost.model_json_schema()['properties']['text']
    assert ThreadPost(text='x' * 280, chunk_ids=['M0']).text == 'x' * 280
    with pytest.raises(ValidationError):
        ThreadPost(text='x' * 281, chunk_ids=['M0'])
