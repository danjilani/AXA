"""Deterministic numbering and terminal presentation; never truncate post text."""

import re
import json
from pathlib import Path
import shutil
import textwrap


def post_body(text):
    # Only strip explicit thread-number tags, never ordinary fractions such as 1/2.
    return re.sub(r'^(?:\[\d+/\d+\]\s*)+', '', text.strip())


def number_posts(posts):
    total = len(posts)
    numbered = []
    for index, post in enumerate(posts, 1):
        body = post_body(post['text'])
        prefix = f'[{index}/{total}] '
        text = prefix + body
        numbered.append({**post, 'text': text, 'post_number': index,
                         'character_count': len(text), 'body_character_limit': 280 - len(prefix),
                         'within_limit': len(text) <= 280})
    return numbered


def state_posts(state):
    if state.get('thread_posts'):
        return state['thread_posts']
    return [{'text': paragraph.strip(), 'chunk_ids': []}
            for paragraph in state.get('current_thread', '').split('\n\n') if paragraph.strip()]


def render_numbered_thread(state):
    return '\n\n'.join(post['text'] for post in number_posts(state_posts(state)))


def save_thread_artifacts(state, output):
    """Save the same raw state and numbered thread used by the trial runner."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'state.json').write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    (output / 'thread.md').write_text(render_numbered_thread(state) + '\n', encoding='utf-8')


def format_thread_preview(state, width=None):
    posts = number_posts(state_posts(state))
    width = width or max(32, min(shutil.get_terminal_size(fallback=(88, 24)).columns - 2, 96))
    line = '-' * min(width, 72)
    lines = [line, f'X THREAD PREVIEW - {len(posts)} posts', line]
    if not posts:
        lines.append('No draft available.')
    for post in posts:
        for paragraph in post['text'].splitlines():
            lines.append(textwrap.fill(paragraph, width=width, subsequent_indent='      ',
                                       break_long_words=False, break_on_hyphens=False))
        lines.append(f"  ({post['character_count']}/280 characters" +
                     (')' if post['within_limit'] else ' - OVER LIMIT)'))
        lines.append('')
    lines.append(line)
    return '\n'.join(lines)


def format_post_evidence(state, post_number=None):
    posts = state_posts(state)
    if post_number is not None and not 1 <= post_number <= len(posts):
        return f'Choose a post number between 1 and {len(posts)}.'
    chosen = enumerate(posts, 1) if post_number is None else [(post_number, posts[post_number - 1])]
    sources = {chunk['chunk_id']: chunk for chunk in state.get('retrieved_chunks', [])}
    lines = ['=== SUPPORTING EVIDENCE ===']
    shown = set()
    for index, post in chosen:
        ids = post.get('chunk_ids', [])
        lines.append(f"Post [{index}/{len(posts)}] sources: {', '.join(ids) or 'not recorded'}")
        for chunk_id in ids:
            if chunk_id in shown:
                continue
            shown.add(chunk_id)
            chunk = sources.get(chunk_id)
            if chunk:
                lines.append(f"[{chunk_id}] {chunk.get('document_name', '')}\n{chunk['chunk_text']}\n")
            else:
                lines.append(f'[{chunk_id}] Source passage unavailable in this state.')
    return '\n'.join(lines)
