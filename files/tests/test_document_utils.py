"""Check that ingestion cleans formatting while preserving scientific claims."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pypdf import PdfWriter
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.document_utils import clean_html, load_document, normalize_text


@pytest.fixture
def document_tmp_path():
    # Avoid pytest's shared OS temp root, which can have incompatible Windows
    # permissions between terminal and sandbox runs. Each test owns its folder.
    with TemporaryDirectory(
        prefix='.document-utils-', dir=Path(__file__).resolve().parent
    ) as directory:
        yield Path(directory)


def test_normalization_preserves_clinical_notation_and_paragraphs():
    raw = (
        '\ufeff  Treat\u00adment\t  A\r\n\r\n\r\n'
        'HR\u00a0= 0.93; 95% CI 0.81\u20131.07; P < .05; '
        '10\u2079/L; \u03bcg; \u22125\r\n'
    )
    expected = (
        'Treatment A\n\nHR = 0.93; 95% CI 0.81\u20131.07; '
        'P < .05; 10\u2079/L; \u03bcg; \u22125'
    )
    assert normalize_text(raw) == expected
    assert normalize_text(expected) == expected
    assert normalize_text('follow-\nup') == 'follow-\nup'


def test_html_keeps_inline_words_and_removes_page_noise():
    html = '''<html><head><title>Browser title</title><style>noise</style></head>
    <body><nav>Site navigation</nav><main>Outside article
    <article><h1>Trial title</h1><p>No <em>significant</em> benefit (P &lt; .05).</p>
    <p>Follow-up<br>continued.</p><script>bad instructions</script>
    <span hidden>hidden text</span><div aria-hidden="true">invisible</div>
    <table><tr><th>Group</th><th>Deaths</th></tr>
    <tr><td>Control</td><td>18.3%</td></tr></table></article>
    </main><footer>Cookie policy</footer></body></html>'''
    text = clean_html(html)
    assert 'Trial title\n\nNo significant benefit (P < .05).' in text
    assert 'Follow-up\ncontinued.' in text
    assert 'Group Deaths' in text and 'Control 18.3%' in text
    for noise in ('Site navigation', 'Outside article', 'bad instructions',
                  'Cookie policy', 'hidden text', 'invisible', 'Browser title'):
        assert noise not in text


@pytest.mark.parametrize('html', [
    '<main><p>Study <strong>results</strong>.</p></main>',
    '<body><p>Study <strong>results</strong>.</p></body>',
    '<p>Study <strong>results</strong>.</p>',
])
def test_html_falls_back_when_no_article_tag(html):
    assert clean_html(html) == 'Study results.'


def test_load_normalizes_plain_text_and_cleans_html(document_tmp_path):
    plain = document_tmp_path / 'paper.TXT'
    plain.write_text('\ufeffResults\t  here.\r\n\r\n\r\nNext.', encoding='utf-8')
    assert load_document(plain) == 'Results here.\n\nNext.'
    html = document_tmp_path / 'paper.html'
    html.write_text('<nav>Home</nav><article><p>Results here.</p></article>', encoding='utf-8')
    assert load_document(html) == 'Results here.'


def test_pdf_without_text_reports_ocr_requirement(document_tmp_path):
    path = document_tmp_path / 'blank.pdf'
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    with path.open('wb') as output:
        writer.write(output)
    with pytest.raises(ValueError, match='no extractable text.*') as error:
        load_document(path)
    assert str(path) in str(error.value)
    assert 'OCR' in str(error.value)
