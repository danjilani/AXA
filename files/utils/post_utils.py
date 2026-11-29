"""Conservative post-boundary checks, not a full grammar or factuality checker."""

import re


def omit_decoding_length_limit(schema):
    """Keep Pydantic length validation without a decoder cutting a JSON string short."""
    schema.pop('maxLength', None)


def post_boundary_problems(text):
    problems = []
    # A source URL or hashtag may follow an otherwise complete sentence.
    core = text.strip()
    while re.search(r'\s+(?:#\S+|https?://\S+)\s*$', core):
        core = re.sub(r'\s+(?:#\S+|https?://\S+)\s*$', '', core).rstrip()
    ending = core.rstrip('\"\'\u201d\u2019)\u005d')
    if ending.endswith(('...', '\u2026')):
        problems.append('Do not end on an ellipsis or leave a sentence for the next post.')
    elif not ending.endswith(('.', '!', '?')):
        problems.append('End the post with a complete sentence and terminal punctuation; '
                        'rewrite the idea instead of cutting a word or clause to fit.')
    stack = []
    pairs = {')': '(', ']': '['}
    for character in text:
        if character in ('(', '['):
            stack.append(character)
        elif character in pairs:
            if not stack or stack.pop() != pairs[character]:
                problems.append('Repair unmatched parentheses or square brackets.')
                break
    else:
        if stack:
            problems.append('Repair unmatched parentheses or square brackets.')
    if text.count('**') % 2 or text.count('`') % 2:
        problems.append('Remove or complete dangling Markdown formatting.')
    return problems
