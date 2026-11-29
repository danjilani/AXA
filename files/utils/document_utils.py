from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup
from pathlib import Path
import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize whitespace without changing scientific notation or paragraph breaks.

    Preserve case, punctuation, units, and Unicode symbols (including superscripts).
    Do not guess how to join hyphenated words or repair PDF column ordering.
    """
    text = unicodedata.normalize('NFC', text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = text.replace('\u2028', '\n').replace('\u2029', '\n\n')
    text = text.replace('\u00ad', '').replace('\ufeff', '')
    text = re.sub(r'[^\S\n]+', ' ', text)
    text = '\n'.join(line.strip() for line in text.split('\n'))
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def clean_html(html: str) -> str:
    """Extract article text, keeping block boundaries and inline text together.

    Prefer an article or main element over the full page. This is text extraction,
    not a defense against prompt injection in the article's visible content.
    """
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup.select(
        'head, script, style, noscript, template, nav, footer, aside, '
        'form, button, input, svg, [hidden], [aria-hidden="true"]'
    ):
        tag.decompose()
    content = soup.find('article') or soup.find('main') or soup.body or soup
    for tag in content.find_all('br'):
        tag.replace_with('\n')
    for tag in content.find_all(['td', 'th']):
        tag.append(' ')
    for tag in content.find_all([
        'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'div', 'section',
        'li', 'tr', 'blockquote', 'pre', 'figure', 'figcaption', 'hr',
    ]):
        tag.insert_before('\n\n')
        tag.append('\n\n')
    return normalize_text(content.get_text())

def load_document(file_path):
    """
    Load a document from the specified file path.

    Args:
        file_path (str | Path): The path to the document file.

    Returns:
        str: Normalized text; HTML markup and page navigation are removed.

    Raises:
        ValueError: For unsupported formats or PDFs with no extractable text.
            Image-only PDFs need a separate OCR step, which is not performed here.
    """

    file_path = Path(file_path)
    extension = file_path.suffix.lower()
    if extension in ('.txt', '.md'):
        text = file_path.read_text(encoding='utf-8')
    elif extension == '.pdf':
        reader = PdfReader(file_path)
        # Some pages (for example, scanned images) have no extractable text.
        text = '\n\n'.join(page.extract_text() or '' for page in reader.pages)
        if not normalize_text(text):
            raise ValueError(
                f'PDF has no extractable text: {file_path}. '
                'It may be scanned or image-only; run OCR before loading it.'
            )
    elif extension == '.docx':
        doc = Document(file_path)
        text = '\n\n'.join(para.text for para in doc.paragraphs)
    elif extension in ('.html', '.htm'):
        return clean_html(file_path.read_text(encoding='utf-8'))
    else:
        raise ValueError(f"Unsupported file format: {file_path}")
    return normalize_text(text)

def chunk_document(document: str, chunk_size: int = 1000, overlap: int = 200, \
                   source_relevance : str = 'Misc', startidx : int = 0) -> list[str]:
    """
    Chunk a document into smaller parts.

    Args:
        document (str): The content of the document.
        chunk_size (int): Maximum number of characters per chunk; must be positive.
        overlap (int): Target character overlap, from zero to less than chunk_size.
            Actual overlap can be smaller to preserve natural text boundaries.
        source_relevance (str): The relevance of the source document (e.g., 'Main', 'Supplementary', 'Media').
        startidx (int): The starting index for chunking.
    Returns:
        list[str]: Nonempty text chunks, or an empty list for blank input.

    Raises:
        TypeError: If document is not a string or sizes are not integers.
        ValueError: If chunk_size or overlap is outside its allowed range.
    """

    if not isinstance(document, str):
        raise TypeError('document must be a string')
    if type(chunk_size) is not int or type(overlap) is not int:
        raise TypeError('chunk_size and overlap must be integers')
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    if not 0 <= overlap < chunk_size:
        raise ValueError('overlap must satisfy 0 <= overlap < chunk_size')

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=['\n\n', '\n', ' ', ''],
        is_separator_regex=False,
    )

    chunks = splitter.split_text(document)
    prepended_chunks = prepend_source_relevance(chunks, source_relevance, startidx)
    
    return prepended_chunks

def prepend_source_relevance(chunks: list[str], source_relevance: str, startidx: int = 0) -> list[str]:
    """
    Prepend the source relevance to each chunk.

    Args:
        chunks (list[str]): The list of text chunks.
        source_relevance (str): The relevance of the source document (e.g., 'Main', 'Supplementary', 'Media').
        startidx (int): The starting index for chunking.

    Returns:
        list[str]: The list of text chunks with source relevance prepended.
    """

    if source_relevance == 'Main':
        stype = 'M'
    elif source_relevance == 'Supplementary':
        stype = 'S'
    else:
        stype = 'O'  # Other

    return [f"[{stype}{i}]: {chunk}" for i, chunk in enumerate(chunks, start=startidx)]

def get_fps(article_name: str | None = None) -> list[Path]:
    """
    Get the file paths of all documents in the 'docs' directory.

    Returns:
        list[Path]: A list of file paths for all documents in the 'docs' directory.
    """

    if article_name is None:
        article_name = input("Enter article (peptic, vitamins, andromeda, preoxi, prevent, challenge): ")
    article_name = article_name.strip().lower()

    # Get Documents File Path 
    doc_dir = Path(__file__).parent.parent / "documents"

    if 'peptic' in article_name:
        doc_dir = doc_dir / 'PEPTIC'
    elif 'vitamins' in article_name:
        doc_dir = doc_dir / 'VITAMINS'
    elif 'adromeda' in article_name or 'andromeda' in article_name:
        doc_dir = doc_dir / 'ADROMEDA-SHOCK-2'
    elif article_name in ('preoxi', 'prevent', 'challenge'):
        doc_dir = doc_dir / article_name.upper()
    elif article_name in ('hydroclimate', 'hydroclimate-volatility'):
        doc_dir = doc_dir / 'HYDROCLIMATE-VOLATILITY'
    elif article_name in ('flash2', 'flashattention2', 'flash-attention-2'):
        doc_dir = doc_dir / 'FLASH-ATTENTION-2'
    elif article_name in ('mapgeometry', 'google-maps-geometry'):
        doc_dir = doc_dir / 'GOOGLE-MAPS-GEOMETRY'
    else:
        raise ValueError(f"Unknown article name: {article_name}")
        

    fps = []
    fps.append(doc_dir / 'paper/paper.txt')
    for fp in sorted((doc_dir / 'supplementary').glob('*.pdf')):
        fps.append(fp)

    return fps

if __name__ == "__main__":
    # Example usage
    file_path = input("Enter the path to the document file: ")
    document_content = load_document(file_path)
    chunks = chunk_document(document_content, chunk_size=1000, overlap=200, source_relevance="Main", startidx=0)
    for chunk in chunks:
        print(f"\n{chunk}\n{'-' * 40}")
