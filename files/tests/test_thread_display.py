"""Review the actual numbered export without mutating model/checkpoint content."""

import asyncio
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from langchain_core.runnables import RunnableLambda
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import AXA
from AXA_eval import load_selected_post
from utils.thread_display import (number_posts, post_body, render_numbered_thread,
                                 format_thread_preview, format_post_evidence)


def draft():
    posts = [{'text': f'Finding {i}.', 'chunk_ids': [f'M{i}']} for i in range(1, 9)]
    return {'thread_posts': posts, 'current_thread': '\n\n'.join(p['text'] for p in posts),
            'retrieved_chunks': [{'chunk_id': f'M{i}', 'chunk_text': f'Evidence passage {i}.', 'fp': 'paper.txt'}
                                 for i in range(1, 9)],
            'stop_reason': 'complete', 'revision_count': 0, 'max_revisions': 3, 'human_feedback': ''}


def test_numbered_export_preserves_original_posts_and_citations():
    state = draft()
    original = deepcopy(state)
    posts = number_posts(state['thread_posts'])
    assert posts[2]['text'] == '[3/8] Finding 3.'
    assert posts[2]['chunk_ids'] == ['M3']
    assert render_numbered_thread(state).split('\n\n')[-1] == '[8/8] Finding 8.'
    assert state == original


@pytest.mark.parametrize(('text', 'expected'), [
    ('[3/8] Finding.', 'Finding.'), ('[1/2] [3/8] Finding.', 'Finding.'),
    ('1/2 of participants improved.', '1/2 of participants improved.'),
])
def test_only_explicit_number_tags_are_removed(text, expected):
    assert post_body(text) == expected
    posts = number_posts([{'text': text}])
    assert number_posts(posts) == posts


@pytest.mark.parametrize(('count', 'budget'), [(8, 274), (10, 272)])
def test_prefix_is_included_in_final_character_budget(count, budget):
    posts = number_posts([{'text': 'x' * budget} for _ in range(count)])
    assert posts[-1]['text'].startswith(f'[{count}/{count}] ')
    assert posts[-1]['character_count'] == 280
    assert posts[-1]['within_limit']
    assert not number_posts([{'text': 'x' * (budget + 1)} for _ in range(count)])[-1]['within_limit']


def test_preview_flags_long_legacy_post_without_truncating_it():
    text = 'x' * 280
    preview = format_thread_preview({'current_thread': text})
    assert text in preview
    assert 'OVER LIMIT' in preview


def test_evidence_can_be_selected_by_post():
    evidence = format_post_evidence(draft(), 3)
    assert 'Evidence passage 3.' in evidence
    assert 'Evidence passage 2.' not in evidence
    assert 'between 1 and 8' in format_post_evidence(draft(), 9)


def test_review_shows_thread_immediately_before_decision(monkeypatch, capsys):
    def accept(prompt):
        output = capsys.readouterr().out
        assert '[1/8] Finding 1.' in output
        assert '[8/8] Finding 8.' in output
        assert 'Evidence passage' not in output
        assert 'E3' in prompt
        return 'y'
    monkeypatch.setattr('builtins.input', accept)
    result = AXA.human_review(draft(), SimpleNamespace(context=AXA.AXAContext(review_enabled=True)))
    assert result['human_approved']


def test_review_details_remain_visible_until_view_requested(monkeypatch, capsys):
    answers = iter(['e3', 's', 'v', 'n'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    result = AXA.human_review(draft(), SimpleNamespace(context=AXA.AXAContext(review_enabled=True)))
    output = capsys.readouterr().out
    assert output.count('X THREAD PREVIEW') == 2
    assert 'Evidence passage 3.' in output
    assert 'Evidence passage 2.' not in output
    assert output.rfind('X THREAD PREVIEW') > output.index('Evidence passage 3.')
    assert result['review_decision'] == 'revise'


def test_evidence_command_does_not_automatically_reprint_thread(monkeypatch, capsys):
    calls = 0
    def respond(prompt):
        nonlocal calls
        calls += 1
        output = capsys.readouterr().out
        assert '[V] View Thread' in prompt
        if calls == 1:
            assert 'X THREAD PREVIEW' in output
            return 'e3'
        assert 'Evidence passage 3.' in output
        assert 'X THREAD PREVIEW' not in output
        return 'y'
    monkeypatch.setattr('builtins.input', respond)
    AXA.human_review(draft(), SimpleNamespace(context=AXA.AXAContext(review_enabled=True)))


def test_feedback_prompt_shows_post_numbers(monkeypatch, capsys):
    def feedback(_):
        assert '[3/8] Finding 3.' in capsys.readouterr().out
        return 'Rewrite post 3.'
    monkeypatch.setattr('builtins.input', feedback)
    assert AXA.human_revision(draft())['human_feedback'] == 'Rewrite post 3.'


def test_generator_rejects_body_that_only_exceeds_limit_after_numbering():
    class Writer:
        def with_structured_output(self, *args, **kwargs):
            return RunnableLambda(lambda _: {'posts': [{'text': 'x' * 274 + '.', 'chunk_ids': ['M1']}]
                                  * 8, 'complete': True, 'reason': 'Done.'})
    state = {**draft(), 'iteration': 1, 'max_iterations': 1, 'task_prompt': 'Summarize.'}
    with pytest.raises(AXA.DraftValidationError, match='281 characters including its'):
        asyncio.run(AXA.generate_draft(state, Writer()))


def test_evaluation_ignores_export_numbering():
    with TemporaryDirectory(dir=Path(__file__).parent) as directory:
        folder = Path(directory)
        (folder / 'thread.md').write_text(render_numbered_thread(draft()), encoding='utf-8')
        text, _ = load_selected_post(folder, 'peptic', 3)
        assert text == 'Finding 3.'
