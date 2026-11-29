"""Download the three clinical replacements, full papers and complete human threads.

References are clinical commentary, not verified paper-author threads. No model runs.
Existing files are reused by the common downloader. Retired datasets are preserved.
"""
from concurrent.futures import ThreadPoolExecutor
import json

from download_evaluation_papers import BASE, collect

PAPERS = [
    dict(folder='PREOXI', key='preoxi',
         title='Noninvasive Ventilation for Preoxygenation during Emergency Intubation',
         landing='https://pmc.ncbi.nlm.nih.gov/articles/PMC11282951/',
         pdf='https://www.mercurymed.com/wp-content/uploads/Noninvasive-Ventilation-for-preoxygenation.pdf',
         version='Published NEJM article (2024); public Mercury Medical-hosted copy',
         author='IMCrit', handle='IM_Crit_', tweet_id='1962990888172585282', expected_posts=12,
         archive='https://threadreaderapp.com/thread/1962990888172585282.html',
         supplement='https://pmc.ncbi.nlm.nih.gov/articles/instance/11282951/bin/NIHMS2008683-supplement-Supplemental_Appendix.pdf',
         reference_relationship='Independent clinical commentator; paper-author identity not verified',
         selection_note='Clinical replacement for FlashAttention-2. Full thread discusses the randomized '
                        'comparison, hypoxemia endpoint, safety, limitations and implications.'),
    dict(folder='PREVENT', key='prevent',
         title='Bag-Mask Ventilation during Tracheal Intubation of Critically Ill Adults',
         landing='https://pmc.ncbi.nlm.nih.gov/articles/PMC6423976/',
         pdf='https://broomedocs.com/wp-content/uploads/2019/03/PreVent.pdf',
         version='Published NEJM article (2019); public Broome Docs clinical-education mirror',
         author='IMCrit', handle='IM_Crit_', tweet_id='1961881424908198132', expected_posts=11,
         archive='https://threadreaderapp.com/thread/1961881424908198132.html',
         supplement='https://pmc.ncbi.nlm.nih.gov/articles/instance/6423976/bin/NIHMS1523729-supplement-Supplement1.pdf',
         reference_relationship='Independent clinical commentator; paper-author identity not verified',
         selection_note='Clinical replacement for Hydroclimate Volatility. Full trial-specific thread '
                        'covers ventilation during induction, oxygenation results, aspiration and interpretation.'),
    dict(folder='CHALLENGE', key='challenge',
         title='Structured Exercise after Adjuvant Chemotherapy for Colon Cancer',
         landing='https://www.nejm.org/doi/full/10.1056/NEJMoa2502760',
         pdf='https://ccevent.site/wp-content/uploads/2026/02/36-1-Exercise-after-colon-cancer-NEJM-2025.pdf',
         version='Published NEJM article (2025); public clinical-education mirror',
         author='Nick Mark', handle='nickmmark', tweet_id='1929273606472597610', expected_posts=16,
         archive='https://threadreaderapp.com/thread/1929273606472597610.html',
         supplement='https://www.nejm.org/doi/suppl/10.1056/NEJMoa2502760/suppl_file/nejmoa2502760_appendix.pdf',
         reference_relationship='Independent clinical commentator, not a paper author',
         selection_note='Clinical replacement for Google Maps Geometry; oncology adds a different '
                        'clinical setting. Complete thread discusses trial design, survival, harms and impact.'),
]


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(collect, PAPERS))
    lines = ['# Clinical evaluation replacements', '',
             'Active cases: VITAMINS, ANDROMEDA-SHOCK-2, PREOXI, PREVENT, CHALLENGE.', '',
             'The three new references are clinical commentary, not verified study-author threads. '
             'GT is a comparison reference, not an error-free statement of scientific truth.', '',
             'Retired cross-domain datasets and old smoke results are retained for provenance. '
             'The active manifest excludes them; do not reuse the old experiment directory.', '']
    lines += [f"- [{spec['title']}]({spec['folder']}/README.md): {item['posts']} posts, {item['coverage']}."
              for spec, item in zip(PAPERS, results)]
    (BASE / 'CLINICAL_SOURCES.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
