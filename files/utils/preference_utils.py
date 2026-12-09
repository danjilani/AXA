"""Consent-based local writing preferences; distinct from graph checkpoints."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import re
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ConfigDict, Field

BASE = Path(__file__).resolve().parents[1]
DEFAULT_MEMORY_PATH = BASE / 'user_preferences.db'


class PreferenceProposal(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    category: Literal['tone', 'structure', 'detail', 'audience', 'format']
    preference: str = Field(min_length=1, max_length=300)
    feedback_quote: str = Field(min_length=1, max_length=500)
    rationale: str = Field(min_length=1, max_length=500)


class PreferenceInference(BaseModel):
    model_config = ConfigDict(extra='forbid')
    preferences: list[PreferenceProposal] = Field(max_length=5)


def normalize(text):
    return ' '.join(text.split()).casefold()


def list_preferences(path=DEFAULT_MEMORY_PATH, *, limit=None):
    path = Path(path)
    if not path.exists():
        return []
    # Read-only reads do not create a memory database or silently repair corruption.
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(row) for row in conn.execute('SELECT * FROM preferences ORDER BY updated_at, id')]
    return rows[-limit:] if limit else rows


def save_preference(path, proposal):
    """Call only after explicit approval. Stable proposal IDs make saves idempotent."""
    text = proposal['preference'].strip()
    if not text or len(text) > 300:
        raise ValueError('Preference must contain 1–300 characters.')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS preferences (
            id TEXT PRIMARY KEY, category TEXT NOT NULL, preference TEXT NOT NULL,
            normalized TEXT NOT NULL UNIQUE, feedback_quote TEXT NOT NULL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL)''')
        conn.execute('INSERT OR IGNORE INTO preferences VALUES (?, ?, ?, ?, ?, ?, ?)',
                     (proposal['proposal_id'], proposal['category'], text, normalize(text),
                      proposal['feedback_quote'], now, now))
        row = conn.execute('SELECT id FROM preferences WHERE id=? OR normalized=?',
                           (proposal['proposal_id'], normalize(text))).fetchone()
    return row[0]


def change_preference(path, preference_id, text=None):
    """Explicit user correction/deletion, without touching checkpoints or results."""
    if not Path(path).exists():
        raise ValueError('No saved preferences exist.')
    if text is not None and (not text.strip() or len(text.strip()) > 300):
        raise ValueError('Preference must contain 1–300 characters.')
    with closing(sqlite3.connect(path)) as conn, conn:
        if text is None:
            cursor = conn.execute('DELETE FROM preferences WHERE id=?', (preference_id,))
        else:
            cursor = conn.execute('UPDATE preferences SET preference=?, normalized=?, updated_at=? WHERE id=?',
                                  (text.strip(), normalize(text), datetime.now(timezone.utc).isoformat(), preference_id))
        if not cursor.rowcount:
            raise ValueError('Preference ID was not found.')


def clear_preferences(path):
    if Path(path).exists():
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute('DELETE FROM preferences')


async def infer_preferences(feedback, existing, model, config=None):
    inference = model.with_structured_output(PreferenceInference, method='json_schema')
    correction = None
    for attempt in range(4):
        payload = {'human_feedback': feedback, 'existing_preferences': [
            {'category': p['category'], 'preference': p['preference']} for p in existing]}
        if correction:
            payload['validation_correction'] = correction
        output = None
        try:
            output = await inference.ainvoke([
                SystemMessage(content=(BASE / 'prompts' / 'preference_inference.txt').read_text(encoding='utf-8')),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ], config=config)
            result = PreferenceInference.model_validate(output)
            seen = {normalize(p['preference']) for p in existing}
            proposals = []
            for item in result.preferences:
                if normalize(item.feedback_quote) not in normalize(feedback):
                    raise ValueError('Inferred preferences must quote the actual human feedback.')
                if re.search(r'\bposts?\s*#?\s*\d+\b|\b[MS]\d+\b', item.preference, re.I):
                    raise ValueError('Preference is tied to a particular post number or source ID. '
                                     'Generalize the writing style for future threads, or omit the proposal.')
                if normalize(item.preference) in seen:
                    continue
                seen.add(normalize(item.preference))
                proposals.append({**item.model_dump(), 'proposal_id': str(uuid4())})
            return proposals
        except (ValueError, OutputParserException) as error:
            if attempt == 3:
                raise ValueError(f'Could not infer valid reusable preferences after 4 attempts: {error}') from error
            correction = {'error': str(error), 'previous_output': output.model_dump() if isinstance(output, BaseModel) else output,
                          'instruction': 'Return the complete corrected PreferenceInference. Proposals describe '
                                         'future X-thread writing defaults, not edits to a numbered post or the paper.'}


def confirm_preferences(proposals, path):
    """One explicit save decision per proposal; Enter/EOF/interrupt never approve."""
    decisions = []
    for proposal in proposals:
        existing = list_preferences(path)
        already = next((p for p in existing if p['id'] == proposal['proposal_id'] or
                        normalize(p['preference']) == normalize(proposal['preference'])), None)
        if already:
            decisions.append({'proposal_id': proposal['proposal_id'], 'decision': 'already_saved', 'id': already['id']})
            continue
        proposed = dict(proposal)
        while True:
            print(f"\nSuggested preference for future threads [{proposed['category']}]:\n  {proposed['preference']}")
            print(f"Based on your feedback: {proposal['feedback_quote']}\nWhy: {proposal['rationale']}")
            try:
                choice = input('[Y] Save preference  [E] Edit before saving  [N] Skip: ').strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = 'n'
            if choice in ('n', 'no', ''):
                decisions.append({'proposal_id': proposal['proposal_id'], 'decision': 'declined'})
                break
            if choice in ('y', 'yes'):
                preference_id = save_preference(path, proposed)
                print(f'Saved preference {preference_id}.')
                decisions.append({'proposal_id': proposal['proposal_id'], 'decision': 'saved', 'id': preference_id})
                break
            if choice == 'e':
                try:
                    text = input('Corrected preference (1–300 characters; blank cancels edit): ').strip()
                except (EOFError, KeyboardInterrupt):
                    text = ''
                if 1 <= len(text) <= 300:
                    proposed['preference'] = text
                elif text:
                    print('Preference must contain 1–300 characters.')
                # Editing only changes the preview; Y is still required to save.
            else:
                print('Enter Y, E, or N.')
    return decisions


def validate_preference_choices(proposals, choices):
    """Validate all browser choices without making database writes."""
    known = {p['proposal_id']: p for p in proposals}
    if not isinstance(choices, list) or len(choices) > len(known):
        raise ValueError('Send one choice at most per proposed preference.')
    selected = {}
    for choice in choices:
        if not isinstance(choice, dict) or set(choice) - {'proposal_id', 'action', 'preference'}:
            raise ValueError('Invalid preference choice.')
        proposal_id = choice.get('proposal_id')
        if not isinstance(proposal_id, str) or proposal_id not in known or proposal_id in selected:
            raise ValueError('Preference IDs must match unique proposals shown for this run.')
        if choice.get('action') not in ('save', 'skip'):
            raise ValueError('Choose save or skip for each preference.')
        text = choice.get('preference', known[proposal_id]['preference'])
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 300:
            raise ValueError('Preference must contain 1–300 characters.')
        selected[proposal_id] = {**choice, 'preference': text.strip()}
    return selected


def apply_preference_choices(proposals, choices, path):
    """Save only explicitly selected, trusted proposals; omitted items decline.

    Validate the entire request before writing anything. Metadata comes from
    checkpointed proposals, never from client-supplied quotes or categories.
    """
    selected = validate_preference_choices(proposals, choices)
    decisions = []
    for proposal in proposals:
        choice = selected.get(proposal['proposal_id'])
        if not choice or choice['action'] == 'skip':
            decisions.append({'proposal_id': proposal['proposal_id'], 'decision': 'declined'})
            continue
        existing = next((p for p in list_preferences(path) if p['id'] == proposal['proposal_id'] or
                         normalize(p['preference']) == normalize(choice['preference'])), None)
        preference_id = existing['id'] if existing else save_preference(path, {**proposal,
            'preference': choice['preference']})
        decisions.append({'proposal_id': proposal['proposal_id'],
                          'decision': 'already_saved' if existing else 'saved', 'id': preference_id})
    return decisions


def main():
    parser = argparse.ArgumentParser(description='Inspect, correct, or delete explicitly approved writing preferences.')
    parser.add_argument('--path', type=Path, default=DEFAULT_MEMORY_PATH)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    edit = sub.add_parser('edit'); edit.add_argument('id'); edit.add_argument('text')
    delete = sub.add_parser('delete'); delete.add_argument('id')
    sub.add_parser('clear')
    args = parser.parse_args()
    if args.command == 'list':
        print(json.dumps(list_preferences(args.path), indent=2, ensure_ascii=False))
    elif args.command == 'edit':
        change_preference(args.path, args.id, args.text)
    elif args.command == 'delete':
        change_preference(args.path, args.id)
    else:
        clear_preferences(args.path)


if __name__ == '__main__':
    main()
