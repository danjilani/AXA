"""Scripted success responses for tests focused on other graph behaviors."""


def revision_response(schema, data):
    if schema.__name__ == 'PreferenceInference':
        return {'preferences': []}
    if schema.__name__ == 'RevisionChecklist':
        return {'requirements': [{'request': data['feedback'], 'feedback_quote': data['feedback'],
                                  'post_numbers': [], 'requires_change': True}]}
    if schema.__name__ == 'RevisionVerification':
        return {'requirements': [{'requirement_id': item['requirement_id'], 'status': 'met',
                                  'explanation': 'Synthetic requested change was applied.'}
                                 for item in data['checklist']['requirements']],
                'post_checks': [{'post_number': item['post_number'], 'has_factual_claims': True,
                                 'supported': True, 'explanation': 'Supported in synthetic test.',
                                 'evidence': [{'chunk_id': item['cited_chunk_ids'][0],
                                               'quote': data['cited_passages'][item['cited_chunk_ids'][0]][:200]}]}
                                for item in data['post_evidence']]}
    return None
