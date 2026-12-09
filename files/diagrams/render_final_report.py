"""Build the four-page report plus references from REPORT_FINAL.md.

Optional authoring dependencies: reportlab, pymupdf. These are not AXA runtime
dependencies. Run from the project root with the report-builder environment.
"""
import html
from pathlib import Path
import re
from urllib.parse import quote

import pymupdf
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
from reportlab.graphics import renderSVG
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak,
                               Table, TableStyle, KeepTogether)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT
QA = ROOT / 'files/results/final-report-build/rendered'
WIDTH = 7.2 * inch
REPOSITORY_BLOB = ('https://github.com/usc-agentic/'
                   'ee599-designing-and-building-autonomous-ee599-agentic-applic-danjilani/blob/main/')
INK = colors.HexColor('#20332d')
GRAY = colors.HexColor('#65706b')
SYMBOL_FONT = Path('C:/Windows/Fonts/seguisym.ttf')
if SYMBOL_FONT.exists():
    pdfmetrics.registerFont(TTFont('ReportSymbols', str(SYMBOL_FONT)))
styles = getSampleStyleSheet()
styles.add(ParagraphStyle('ReportTitle', fontName='Times-Bold', fontSize=19, leading=21,
                          textColor=INK, spaceAfter=7))
styles.add(ParagraphStyle('ReportBody', fontName='Times-Roman', fontSize=11, leading=13.3,
                          spaceAfter=6, textColor=colors.HexColor('#202722')))
styles.add(ParagraphStyle('ReportHeading', fontName='Times-Bold', fontSize=12.5, leading=15,
                          spaceBefore=9, spaceAfter=6, keepWithNext=True, textColor=INK))
styles.add(ParagraphStyle('Caption', parent=styles['ReportBody'], fontSize=9.2, leading=11.3,
                          spaceAfter=8, textColor=GRAY))
styles.add(ParagraphStyle('Metadata', parent=styles['Caption'], fontSize=9, spaceAfter=9))
styles.add(ParagraphStyle('ReferenceBody', parent=styles['ReportBody'], fontSize=10.5,
                          leading=12.5, spaceAfter=5))
styles.add(ParagraphStyle('TableText', fontName='Times-Roman', fontSize=9.3, leading=11.2,
                          alignment=TA_CENTER))
styles.add(ParagraphStyle('TableFirst', parent=styles['TableText'], alignment=TA_LEFT))
styles.add(ParagraphStyle('TableHeader', parent=styles['TableText'], fontName='Times-Bold'))


def inline(text):
    text = text.replace('<br>', 'ZZBREAKZZ').replace('<br/>', 'ZZBREAKZZ')
    links = []
    def save_link(match):
        label, href = match.groups()
        target = href if href.startswith(('https://', 'http://')) else REPOSITORY_BLOB + quote(href, safe='/#')
        links.append(f'<link href="{html.escape(target, quote=True)}" color="#284f45">{html.escape(label)}</link>')
        return f'ZZLINK{len(links)-1}ZZ'
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', save_link, text)
    text = html.escape(text)
    text = text.replace('ZZBREAKZZ', '<br/>')
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<i>\1</i>', text)
    text = re.sub(r'`([^`]+)`', r'<font name="Times-Roman">\1</font>', text)
    for symbol, code, label, color in [('✅', 10003, 'PASS', '#245d46'), ('❌', 10007, 'FAIL', '#993b35')]:
        rendered = (f'<font name="ReportSymbols" color="{color}">&#{code};</font>'
                    if SYMBOL_FONT.exists() else label)
        text = text.replace(symbol, rendered)
    for i, link in enumerate(links):
        text = text.replace(f'ZZLINK{i}ZZ', link)
    return text


def architecture():
    drawing = Drawing(WIDTH, 119)
    boxes = [(0, 101, ['Paper + supplements', 'untrusted source text']),
             (119, 135, ['LangGraph agent', 'query / MCP search / write']),
             (272, 112, ['Checks + critic', 'source-linked draft']),
             (402, WIDTH-402, ['Human review', 'accept and save'])]
    for x, width, lines in boxes:
        drawing.add(Rect(x, 65, width, 47, rx=4, ry=4, fillColor=colors.HexColor('#f0f4f0'),
                         strokeColor=colors.HexColor('#b8c8be'), strokeWidth=.7))
        drawing.add(String(x+width/2, 93, lines[0], fontName='Times-Bold', fontSize=9.7,
                           fillColor=INK, textAnchor='middle'))
        drawing.add(String(x+width/2, 78, lines[1], fontName='Times-Roman', fontSize=8.4,
                           fillColor=GRAY, textAnchor='middle'))
    def arrow(x1, y1, x2, y2, dashed=False):
        drawing.add(Line(x1,y1,x2,y2,strokeColor=GRAY,strokeWidth=.75,
                         strokeDashArray=[3,2] if dashed else None))
        if x1 == x2:
            direction = 1 if y2 > y1 else -1
            points = [x2,y2,x2-2.4,y2-direction*4,x2+2.4,y2-direction*4]
        else:
            direction = 1 if x2 > x1 else -1
            points = [x2,y2,x2-direction*4,y2-2.4,x2-direction*4,y2+2.4]
        drawing.add(Polygon(points,fillColor=GRAY,strokeColor=GRAY,strokeWidth=.4))
    for left, right in [(101,119),(254,272),(384,402)]:
        arrow(left+2,88,right-2,88)
    arrow(328,64,328,46,True)
    arrow(328,46,204,46,True)
    arrow(204,46,204,64,True)
    drawing.add(String(266,33,'Optional automatic corrections',fontName='Times-Roman',fontSize=8.5,
                       fillColor=GRAY,textAnchor='middle'))
    arrow(460,64,460,13)
    arrow(460,13,155,13)
    arrow(155,13,155,64)
    drawing.add(Rect(215,7,184,12,fillColor=colors.white,strokeColor=None))
    drawing.add(String(307,10,'Feedback: revise + verify, then review again',fontName='Times-Roman',
                       fontSize=8.5,fillColor=GRAY,textAnchor='middle'))
    drawing.add(String(0,44,'SQLite checkpoints;',fontName='Times-Roman',fontSize=8.3,fillColor=GRAY))
    drawing.add(String(0,32,'separate preference memory',fontName='Times-Roman',fontSize=8.3,fillColor=GRAY))
    return drawing


def table(lines):
    rows = [[part.strip() for part in line.strip().strip('|').split('|')] for line in lines]
    rows = [rows[0], *rows[2:]]
    count = len(rows[0])
    first = 110 if count == 6 else 132
    widths = [first] + [(WIDTH-first)/(count-1)]*(count-1)
    if count == 7:
        widths = [136,23]+[(WIDTH-159)/5]*5
    cells = [[Paragraph(inline(cell),styles['TableHeader' if r==0 else 'TableFirst' if c==0 else 'TableText'])
              for c,cell in enumerate(row)] for r,row in enumerate(rows)]
    result = Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    result.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9efeb')),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f9f7')]),
        ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#bac7bf')),
        ('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#dce4df')),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
        ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
    ]))
    return result


def footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#d6dfd9'))
    canvas.setLineWidth(.4)
    canvas.line(.65*inch, .48*inch, 7.85*inch, .48*inch)
    canvas.setFont('Times-Roman',8)
    canvas.setFillColor(GRAY)
    canvas.drawString(.65*inch,.3*inch,'AXA final report - December 9, 2026')
    canvas.drawRightString(7.85*inch,.3*inch,str(document.page))
    canvas.restoreState()


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    QA.mkdir(parents=True,exist_ok=True)
    diagram = architecture()
    renderSVG.drawToFile(diagram,str(ROOT/'files/diagrams/AXA_Report_Architecture.svg'))
    story = []
    references = False
    blocks = (ROOT/'REPORT_FINAL.md').read_text(encoding='utf-8').split('\n\n')
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if block == '<!-- PAGEBREAK -->':
            story.append(PageBreak())
        elif block.startswith('# '):
            story.append(Paragraph(inline(block[2:]),styles['ReportTitle']))
        elif block.startswith('## '):
            references = references or block == '## References and supporting artifacts'
            story.append(Paragraph(inline(block[3:]),styles['ReportHeading']))
        elif block.startswith('!['):
            story.extend([Spacer(1,3),diagram,Spacer(1,3)])
        elif block.startswith('|'):
            story.append(table(block.splitlines()))
            story.append(Spacer(1,6))
        elif block.startswith('- '):
            for item in block.split('\n- '):
                story.append(Paragraph(inline(item.removeprefix('- ')),styles['ReportBody'],bulletText='-'))
        elif re.match(r'^\d+\. ', block):
            for item in block.splitlines():
                story.append(Paragraph(inline(item), styles['ReferenceBody'] if references else styles['ReportBody']))
        elif block.startswith('*') and block.endswith('*') and not block.startswith('**'):
            story.append(Paragraph(inline(block[1:-1]),styles['Caption']))
        else:
            style = (styles['Metadata'] if block.startswith('Daniel Jilani') else
                     styles['ReferenceBody'] if references else styles['ReportBody'])
            story.append(Paragraph(inline(' '.join(block.splitlines())),style))
    pdf = OUT/'REPORT_FINAL.pdf'
    doc = SimpleDocTemplate(str(pdf),pagesize=(8.5*inch,11*inch),leftMargin=.65*inch,
        rightMargin=.65*inch,topMargin=.55*inch,bottomMargin=.65*inch,
        title='AXA: Evidence-linked research threads',author='Daniel Jilani')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    rendered = pymupdf.open(str(pdf))
    pages = []
    for index,page in enumerate(rendered):
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5))
        pixmap.save(str(QA/f'page-{index+1}.png'))
        pages.append({'page':index+1,'characters':len(page.get_text()),
                      'starts':page.get_text()[:120].replace('\n',' ')})
    print(pdf)
    print(pages)
    return pdf


if __name__=='__main__':
    build()
