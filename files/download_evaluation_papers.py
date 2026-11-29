"""Download the three selected cross-domain papers and public author references.

No generation/evaluation is run. Existing nonempty files are reused, not overwritten.
Third-party tweet archives are labeled as such; incomplete threads stay incomplete.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from pypdf import PdfReader
import requests

from utils.document_utils import load_document

BASE = Path(__file__).resolve().parent / 'documents'
PAPERS = [
    dict(folder='FLASH-ATTENTION-2', key='flash2', title='FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning',
         landing='https://arxiv.org/abs/2307.08691', pdf='https://tridao.me/publications/flash2/flash2.pdf',
         version='Author-hosted July 2023 technical report',
         author='Tri Dao', handle='tri_dao', tweet_id='1680987577913065472', expected_posts=13,
         archive='https://threadreaderapp.com/thread/1680987577913065472.html', supplement=None,
         selection_note='Replaces SELF-RAG: full author thread discusses measured performance (posts 1/6/7), '
                        'implementation/methods (3-5), training implications (7), and future impact (8-9). '
                        'Posts 10-13 are acknowledgements, not additional scientific results.'),
    dict(folder='HYDROCLIMATE-VOLATILITY', key='hydroclimate', title='Hydroclimate volatility on a warming Earth',
         landing='https://www.nature.com/articles/s43017-024-00624-z',
         pdf='https://weatherwest.com/wp-content/uploads/2025/01/Swain-et-al.-2025-Hydroclimate-Volatility-on-a-Warming-Earth-Nature-Reviews-Earth-Environment.pdf',
         version='Published article (2025), author-hosted copy',
         author='Daniel Swain', handle='Weather_West', tweet_id='1877872301137342620', expected_posts=16,
         archive='https://threadreaderapp.com/thread/1877872301137342620.html',
         supplement='https://static-content.springer.com/esm/art%3A10.1038%2Fs43017-024-00624-z/MediaObjects/43017_2024_624_MOESM1_ESM.pdf'),
    dict(folder='GOOGLE-MAPS-GEOMETRY', key='mapgeometry', title='Navigating the Negative Curvature of Google Maps',
         landing='https://doi.org/10.1007/s00283-023-10270-w',
         pdf='https://ymb.web.illinois.edu/wp-content/uploads/2023/04/hyperbolic-maps.pdf',
         version='Author-hosted February 2023 preprint; journal article published in 2023',
         author='Robert Ghrist', handle='prof_g', tweet_id='1657344762897133571', expected_posts=16,
         archive='https://threadreaderapp.com/thread/1657344762897133571.html', supplement=None,
         selection_note='Replaces APERIODIC-MONOTILE: full author thread develops the viewport/finger metric (4-7), '
                        'geodesics and quasi-isometry proposition (8-12), and conclusions/applications (13-14). '
                        'It explicitly distinguishes approximate geometry from exact equality. Post 15 is a literary aside.'),
]


def fetch(url):
    with requests.get(url, timeout=(10, 60), stream=True) as response:
        response.raise_for_status()
        blocks, size = [], 0
        for block in response.iter_content(65536):
            size += len(block)
            if size > 30 * 1024 * 1024:
                raise ValueError('Download exceeded the 30 MiB per-file limit.')
            blocks.append(block)
        return b''.join(blocks)


def download(url, destination, records, *, pdf=False):
    if destination.exists() and destination.stat().st_size:
        data = destination.read_bytes()
    else:
        data = fetch(url)
        if pdf and not data.lstrip().startswith(b'%PDF-'):
            raise ValueError(f'Source returned a non-PDF response: {url}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    records.append({'file': destination.as_posix().split('/documents/', 1)[-1],
                    'source_url': url, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    return data


def threadreader_posts(data, handle):
    soup = BeautifulSoup(data, 'html.parser')
    posts = []
    # Recommended/unrelated threads have no authoritative tweet ID/author attrs.
    for node in soup.select('.content-tweet[data-tweet][data-screenname]'):
        if node['data-screenname'].casefold() != handle.casefold():
            continue
        images = []
        for image in node.select('img'):
            url = image.get('data-src') or image.get('src', '')
            if 'pbs.twimg.com/' in url:
                images.append({'url': url, 'alt': image.get('alt', '')})
        fragment = BeautifulSoup(str(node), 'html.parser')
        for element in fragment.select('script, style, .entity-image, .entity-video'):
            element.decompose()
        for br in fragment.select('br'):
            br.replace_with('\n')
        links = [{'label': a.get_text(' ', strip=True), 'url': a['href']}
                 for a in fragment.select('a[href]') if a['href'].startswith('http')]
        text = fragment.get_text(' ', strip=True)
        text = re.sub(r'[^\S\n]+', ' ', text).strip()
        videos = [{'url': element['src']} for element in node.select('video source[src]')
                  if urlparse(element['src']).hostname == 'video.twimg.com']
        posts.append({'position': len(posts) + 1, 'id': node['data-tweet'], 'author': handle,
                      'url': f"https://x.com/{handle}/status/{node['data-tweet']}",
                      'text': text, 'links': links, 'images': images, 'videos': videos})
    return posts


def collect(spec):
    folder = BASE / spec['folder']
    for name in ('paper', 'supplementary', 'tweets/media'):
        (folder / name).mkdir(parents=True, exist_ok=True)
    records, missing, posts = [], [], []
    paper_info = {}
    try:
        pdf_path = folder / 'paper/paper.pdf'
        download(spec['pdf'], pdf_path, records, pdf=True)
        reader = PdfReader(pdf_path)
        text_source = spec['pdf']
        extraction_note = 'Text extracted from paper.pdf.'
        try:
            text = load_document(pdf_path)
        except Exception:
            if spec['key'] != 'hydroclimate':
                raise
            # This known publisher PDF has a 17 MB vector-graphics stream on
            # page 4. Retry with a bounded parsing budget scoped to this context;
            # keep all other PDF limits and the application's defaults unchanged.
            from pypdf import apply_configuration
            with apply_configuration(stream_parsing_work_maximum_count=8_000_000):
                text = load_document(pdf_path)
            extraction_note = ('All 16 pages extracted from the unchanged published PDF. '
                               'Its large vector figure on page 4 required an 8-million-token per-stream '
                               'parsing budget during this download-only extraction. Other parser limits and '
                               'application defaults were retained. Publisher HTML was not used as full text.')
        if len(text.strip()) < 500:
            raise ValueError('Paper extraction produced unexpectedly little text.')
        (folder / 'paper/paper.txt').write_text(text + '\n', encoding='utf-8')
        data = (folder / 'paper/paper.txt').read_bytes()
        records.append({'file': f"{spec['folder']}/paper/paper.txt", 'source_url': text_source,
                        'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        paper_info = {'pages': len(reader.pages), 'text_characters': len(text), 'extraction_note': extraction_note}
        print(json.dumps({'paper': spec['key'], 'pdf_pages': len(reader.pages), 'text_characters': len(text)}), flush=True)
    except Exception as error:
        missing.append({'component': 'paper', 'url': spec['pdf'], 'reason': str(error)})
    try:
        download(spec['landing'], folder / 'paper/landing_page.html', records)
    except Exception as error:
        missing.append({'component': 'landing page', 'url': spec['landing'], 'reason': str(error)})
    if spec['supplement']:
        try:
            path = folder / 'supplementary/supplement_1.pdf'
            download(spec['supplement'], path, records, pdf=True)
            PdfReader(path)
        except Exception as error:
            missing.append({'component': 'supplement', 'url': spec['supplement'], 'reason': str(error)})
    coverage = 'not_recovered'
    if spec['archive']:
        try:
            data = download(spec['archive'], folder / 'tweets/thread.html', records)
            posts = threadreader_posts(data, spec['handle'])
            if not posts or posts[0]['id'] != spec['tweet_id']:
                raise ValueError('Archive did not contain the expected original author thread.')
            coverage = 'complete_archived_thread' if len(posts) == spec['expected_posts'] else 'partial_archived_thread'
            if len(posts) != spec['expected_posts']:
                missing.append({'component': 'thread posts', 'reason': f"Expected {spec['expected_posts']}, recovered {len(posts)}."})
        except Exception as error:
            missing.append({'component': 'thread archive', 'url': spec['archive'], 'reason': str(error)})
    else:
        # The official Self-RAG repo links this announcement. Its ThreadReader
        # URL currently yields a generic page, not an unrolled thread.
        url = f"https://api.fxtwitter.com/{spec['handle']}/status/{spec['tweet_id']}"
        try:
            data = download(url, folder / 'tweets/announcement_source.json', records)
            tweet = json.loads(data)['tweet']
            if tweet['id'] != spec['tweet_id'] or tweet['author']['screen_name'].casefold() != spec['handle'].casefold():
                raise ValueError('Public mirror did not match the expected author/tweet.')
            media = tweet.get('media') or {}
            posts = [{'position': 1, 'id': tweet['id'], 'author': spec['handle'], 'url': tweet['url'],
                      'text': tweet['text'], 'created_at': tweet.get('created_at'),
                      'images': [{'url': p['url'], 'alt': p.get('altText', '')} for p in media.get('photos', [])],
                      'videos': [{'url': v['url'], 'thumbnail_url': v.get('thumbnail_url')} for v in media.get('videos', [])]}]
            coverage = 'announcement_only_thread_unverified'
            missing.append({'component': 'complete Self-RAG thread',
                'reason': 'Recovered the author announcement from a public FxTwitter mirror. A complete multi-post thread was not verified; ThreadReader returned a generic page. Reply count includes other users and is not a thread length.'})
            (folder / 'tweets/announcement.html').write_text(
                '<!doctype html><meta charset="utf-8"><title>Author announcement (local view)</title>'
                f'<p>Local view derived from public mirror JSON. <a href="{html.escape(tweet["url"])}">Original tweet</a></p>'
                f'<pre>{html.escape(tweet["text"])}</pre>', encoding='utf-8')
        except Exception as error:
            missing.append({'component': 'author announcement', 'url': url, 'reason': str(error)})
    seen = set()
    for post in posts:
        for item in post['images'] + post['videos']:
            url = item['url']
            if url in seen:
                continue
            seen.add(url)
            suffix = Path(urlparse(url).path).suffix or '.bin'
            path = folder / 'tweets/media' / f'{len(seen):02d}{suffix}'
            try:
                download(url, path, records)
                item['local_file'] = path.relative_to(folder / 'tweets').as_posix()
            except Exception as error:
                missing.append({'component': 'tweet media', 'url': url, 'reason': str(error)})
    (folder / 'tweets/tweets.json').write_text(json.dumps(posts, ensure_ascii=False, indent=2), encoding='utf-8')
    relationship = spec.get('reference_relationship', 'Paper-author thread')
    lines = [f"# {spec['title']} — human reference", '', f"Thread author: {spec['author']} (@{spec['handle']})",
             f'Relationship to paper: {relationship}', '',
             f'Coverage: {coverage}', '', 'Reference only: exclude this folder from generation/retrieval.', '']
    for post in posts:
        lines.extend([f"## Post {post['position']}", '', f"Source: {post['url']}", '', post['text'], ''])
        for image in post['images']:
            if image.get('local_file'):
                lines.extend([f"![{image.get('alt', '')}]({image['local_file']})", ''])
        for video in post['videos']:
            if video.get('local_file'):
                lines.extend([f"[Original tweet video]({video['local_file']})", ''])
    (folder / 'tweets/thread.md').write_text('\n'.join(lines), encoding='utf-8')
    supplementary_note = ('Supplementary Information PDF downloaded separately.' if spec['supplement'] else
        'No separate supplement downloaded. Consult the paper for its arguments and any included appendices; '
        'large datasets, model weights, source repositories, and interactive demos were not downloaded.')
    if any(item['component'] == 'supplement' for item in missing):
        supplementary_note = ('Supplement download was unavailable; see sources.json for the URL and access error. '
                              'No supplementary PDF was included in this download.')
    (folder / 'supplementary/README.md').write_text(supplementary_note + '\n', encoding='utf-8')
    (folder / 'README.md').write_text(
        f"# {spec['title']}\n\nPaper version: {spec['version']}.\n\n{paper_info.get('extraction_note', '')}\n\n"
        f"Paper: {spec['landing']}\n\nAuthor reference coverage: **{coverage}** ({len(posts)} posts recovered).\n\n"
        f"Thread relationship to paper: {relationship}.\n\n"
        f"Selection rationale: {spec.get('selection_note', 'Retained environmental reference with substantive author discussion.')}\n\n"
        'Use `paper/paper.txt` plus supplementary PDFs as generation sources. '
        'Keep `tweets/` out of the retrieval corpus: it is reference/evaluation material only.\n\n'
        'Tweet HTML/JSON are public archive/mirror copies, not an authenticated X export. '
        'Text and media retain their original authorship. Source URLs, retrieval time, file hashes, '
        'and any access/completeness limitations are in `sources.json`. No model generation was run.\n\n'
        + supplementary_note + '\n', encoding='utf-8')
    # Hash derived files too; exclude the manifest itself to avoid a recursive hash.
    recorded = {record['file'] for record in records}
    for path in sorted(folder.rglob('*')):
        relative = path.as_posix().split('/documents/', 1)[-1]
        if path.is_file() and path.name != 'sources.json' and relative not in recorded:
            data = path.read_bytes()
            records.append({'file': relative, 'source_url': None, 'bytes': len(data),
                            'sha256': hashlib.sha256(data).hexdigest()})
    manifest = {'paper': spec['key'], 'title': spec['title'], 'paper_url': spec['landing'],
                'version': spec['version'], 'selection_note': spec.get('selection_note'),
                'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
                'paper_info': paper_info, 'thread': {'author': spec['author'], 'handle': spec['handle'],
                    'original_url': f"https://x.com/{spec['handle']}/status/{spec['tweet_id']}",
                    'archive_url': spec['archive'], 'expected_posts': spec['expected_posts'],
                    'posts_downloaded': len(posts), 'coverage_status': coverage},
                'missing': missing, 'files': records}
    (folder / 'sources.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'paper': spec['key'], 'paper_info': paper_info, 'posts': len(posts), 'coverage': coverage, 'issues': len(missing)}


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        summaries = list(pool.map(collect, PAPERS))
    (BASE / 'CROSS_DOMAIN_SOURCES.md').write_text(
        '# Selected cross-domain papers\n\nDownloaded for evaluation preparation only; no generation was run.\n\n'
        + '\n'.join(f"- [{spec['title']}]({spec['folder']}/README.md): {item['posts']} author posts; {item['coverage']}."
                    for spec, item in zip(PAPERS, summaries))
        + '\n\nEarlier short-reference candidates have been removed. '
          'Tweet references are excluded from the generation corpus. '
          'See each sources.json for provenance and gaps.\n',
        encoding='utf-8')
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
