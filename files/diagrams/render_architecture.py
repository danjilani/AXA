"""Render the final AXA block architecture with vector text and print exports.

Run with a Python environment containing matplotlib:
    python files/diagrams/render_architecture.py
No application code, model endpoint or source documents are accessed.
"""
from pathlib import Path
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath


BASE = Path(__file__).resolve().parent
COLORS = {
    'ink': '#152D44', 'muted': '#536779', 'line': '#426889',
    'blue': '#EAF2FC', 'blue_edge': '#37699B',
    'teal': '#E6F5F1', 'teal_edge': '#2C7B6B',
    'purple': '#F0EBF8', 'purple_edge': '#8064AA',
    'amber': '#FFF4DE', 'amber_edge': '#A86B10',
    'gray': '#F2F4F6', 'gray_edge': '#82909C',
}
plt.rcParams.update({'font.family': 'Segoe UI', 'svg.fonttype': 'none',
                     'pdf.fonttype': 42, 'axes.unicode_minus': False})


def render():
    fig, ax = plt.subplots(figsize=(15, 12), dpi=180)
    fig.patch.set_facecolor('white')
    ax.set(xlim=(0, 16), ylim=(-2.75, 10))
    ax.set_axis_off()
    fig.subplots_adjust(left=.012, right=.988, top=.985, bottom=.012)
    box_labels = []

    def text(x, y, value, size=12, color='ink', weight='normal', ha='center', **kwargs):
        return ax.text(x, y, value, fontsize=size, color=COLORS.get(color, color),
                       weight=weight, ha=ha, va='center', linespacing=1.4, **kwargs)

    def box(x, y, w, h, title, body='', tone='blue', dashed=False, title_size=13):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.09',
            facecolor=COLORS[tone], edgecolor=COLORS[tone + '_edge'], linewidth=1.35,
            linestyle=(0, (5, 3)) if dashed else 'solid', zorder=3)
        ax.add_patch(patch)
        title_label = text(x+w/2, y+h*(.72 if body else .5), title, title_size, weight='bold', zorder=4)
        box_labels.append((patch, title_label))
        if body:
            box_labels.append((patch, text(x+w/2, y+h*.34, body, 10.5, zorder=4)))

    def line(points, label=None, label_at=None, color='line', dashed=False, both=False, size=10):
        vertices = [(float(x), float(y)) for x, y in points]
        path = MplPath(vertices, [MplPath.MOVETO] + [MplPath.LINETO]*(len(vertices)-1))
        patch = PathPatch(path, facecolor='none', edgecolor=COLORS.get(color, color),
                          lw=1.45, linestyle=(0, (5, 3)) if dashed else 'solid', zorder=2)
        ax.add_patch(patch)
        def head(previous, tip):
            distance = math.dist(previous, tip)
            ratio = min(.18 / distance, 1.) if distance else 1.
            tail = tuple(b + (a-b)*ratio for a, b in zip(previous, tip))
            ax.add_patch(FancyArrowPatch(tail, tip, arrowstyle='-|>',
                mutation_scale=12, linewidth=1.1, color=COLORS.get(color, color), zorder=2))
        head(vertices[-2], vertices[-1])
        if both:
            head(vertices[1], vertices[0])
        if label:
            text(*label_at, label, size, color=color,
                 bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2}, zorder=5)

    text(.5, 9.70, 'AXA  |  Final block architecture', 23, weight='bold', ha='left')
    text(.5, 9.34, 'Paper-to-X-thread agent • stateful RAG, review, memory and evaluation',
         12.5, 'muted', ha='left')

    # Core application: a logical code boundary, not an OS sandbox.
    ax.add_patch(FancyBboxPatch((5.0, 3.85), 6.0, 4.35,
        boxstyle='round,pad=0.02,rounding_size=0.12', facecolor='#F8FBFF',
        edgecolor=COLORS['blue_edge'], linewidth=1.7, zorder=0))
    text(8, 7.94, 'LANGGRAPH ORCHESTRATOR', 12, 'blue_edge', weight='bold')
    box(5.35, 6.82, 5.3, .82, 'Explicit state + bounded routing',
        'Evidence · draft · feedback · counters · retries')
    box(5.35, 5.50, 5.3, .90, 'Query planner + thread generator',
        'Search / draft loop · canonical citations · validation')
    box(5.35, 4.12, 5.3, .94, 'Critic + revision tools',
        'Manual mode: score once\nAuto mode: bounded revise / regenerate')
    line([(8, 6.82), (8, 6.40)])
    line([(8, 5.50), (8, 5.06)])

    box(5.85, 8.48, 4.30, .70, 'User / terminal interface',
        'Task · selected files · run settings', tone='blue')
    line([(8, 8.48), (8, 8.22)])

    # Source data is deliberately marked as untrusted.
    box(.50, 7.20, 3.60, 1.10, 'Selected paper + supplements',
        'Untrusted text / PDF / HTML\nReference tweets excluded from RAG', tone='amber')
    box(.50, 5.78, 3.60, .94, 'Document utilities',
        'Load · clean · normalize · chunk\nAssign canonical source IDs', tone='teal')
    box(.50, 4.08, 3.60, 1.10, 'Local MCP retrieval server',
        'FastMCP / stdio: search_paper, get_chunk\nBM25 + in-memory vector index', tone='teal', title_size=12.5)
    line([(2.3, 7.20), (2.3, 6.72)])
    line([(2.3, 5.78), (2.3, 5.18)], 'chunk snapshot', (3.14, 5.47), size=9.5)
    line([(4.10, 4.69), (4.55, 4.69), (4.55, 5.95), (5.35, 5.95)], both=True)
    text(4.35, 5.38, 'query / passages + IDs', 9.5, rotation=90,
         bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2}, zorder=5)
    box(.50, 2.45, 3.60, .96, 'Embedding model (Ollama)',
        'Vector indexing + semantic queries', tone='purple', title_size=12)
    line([(2.3, 4.08), (2.3, 3.41)], 'embeddings', (3.12, 3.73),
         color='purple_edge', both=True, size=10)

    box(12, 6.72, 3.50, 1.10, 'Chat model service',
        'Ollama / configured API\nPlan · draft · critique · revise', tone='purple')
    line([(11, 7.23), (12, 7.23)], 'model calls', (11.50, 7.47),
         color='purple_edge', both=True, size=10)
    box(12, 4.82, 3.50, 1.20, 'Optional factual verifier',
        'Source sentences + typed result table\nIndependent claim checks\nDeferred in manual-review mode', tone='gray', dashed=True, title_size=12.5)
    line([(10.65, 4.86), (11.15, 4.86), (11.15, 5.30), (12, 5.30)],
         color='gray_edge', both=True, dashed=True)

    box(12, 2.45, 3.50, 1.13, 'Optional human review',
        'Accept / reject / request revisions\nOr leave issues for later manual review', tone='amber', dashed=True)
    line([(10.65, 4.50), (11.45, 4.50), (11.45, 3.03), (12, 3.03)],
         'draft / feedback', (12.55, 3.97), color='amber_edge', both=True, dashed=True, size=10)

    box(5.35, 2.45, 5.30, .96, 'Saved draft + score + issues',
        'Numbered 5–10 posts · up to 280 characters\nSaved status does not mean factual approval', tone='blue')
    line([(8, 4.12), (8, 3.41)], 'return / export', (9.20, 3.70), size=10)

    # Durable storage and approval boundaries.
    box(.50, .72, 3.60, 1.05, 'Checkpoints (SQLite)',
        'Save graph state\nResume pending work after interruption', tone='teal')
    line([(5.0, 4.35), (4.82, 4.35), (4.82, 1.25), (4.10, 1.25)], both=True, color='teal_edge')
    text(4.62, 2.64, 'save / resume', 9.8, 'teal_edge', rotation=90,
         bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2}, zorder=5)
    box(12, .72, 3.50, 1.05, 'Preference memory (SQLite)',
        'Infer from verified human feedback\nInspect · edit · delete', tone='teal', dashed=True, title_size=12)
    line([(13.75, 2.45), (13.75, 1.77)], 'explicit save approval', (14.15, 2.12),
         color='amber_edge', dashed=True, size=9.5)
    line([(12, 1.22), (11.20, 1.22), (11.20, 3.62), (9.80, 3.62), (9.80, 3.85)],
         color='teal_edge', dashed=True)
    text(11.10, 2.44, 'load approved preferences', 9.5, 'teal_edge', rotation=90,
         bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2}, zorder=5)
    box(5.35, .72, 5.30, 1.05, 'Traces + run artifacts',
        'Model / tool calls · results · errors\nToken usage · elapsed time · saved state', tone='teal')
    line([(6.8, 3.85), (6.8, 3.65), (5.03, 3.65), (5.03, .30), (8, .30), (8, .72)], color='teal_edge')
    text(6.65, .20, 'all stages emit traces', 9.5, 'teal_edge')

    # The evaluator is separate: references never flow into the writer.
    ax.add_patch(FancyBboxPatch((.45, -1.92), 15.10, 1.35,
        boxstyle='round,pad=0.02,rounding_size=0.10', facecolor='#FAFBFC',
        edgecolor='#B8C3CD', linewidth=1.1, zorder=0))
    text(.70, -.78, 'OFFLINE COMPARISON  •  reference threads are used for scoring only',
         10, 'muted', weight='bold', ha='left')
    box(.75, -1.72, 4.05, .67, 'Saved threads + main paper',
        'Human references: evaluator input only', tone='amber', title_size=11.5)
    box(5.55, -1.72, 5.05, .67, 'Independent five-criterion judge',
        'Same rubric + evidence; system identity withheld', tone='purple', title_size=11.5)
    box(11.35, -1.72, 3.90, .67, 'Scores + evaluation metrics',
        'Means · pass@k / pass^k · failures · time', tone='teal', title_size=11.5)
    line([(4.80, -1.38), (5.55, -1.38)])
    line([(10.60, -1.38), (11.35, -1.38)])

    text(.55, -2.22, 'EVALUATED MODE: --manual-review → score once; independent verification deferred; science scores capped at 5.',
         10, 'ink', ha='left', weight='bold')
    text(.55, -2.50, 'Dashed = optional / deferred path. Evaluation disables human interaction and preference memory. Components are logical, not OS sandboxes.',
         9.3, 'muted', ha='left')

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, label in box_labels:
        bounds = patch.get_window_extent(renderer)
        ink = label.get_window_extent(renderer)
        if not (bounds.x0 <= ink.x0 and bounds.x1 >= ink.x1 and
                bounds.y0 <= ink.y0 and bounds.y1 >= ink.y1):
            raise ValueError(f'Text exceeds its block: {label.get_text()}')

    for extension in ('svg', 'pdf', 'png'):
        fig.savefig(BASE / f'AXA_Architecture_Final.{extension}', dpi=220,
                    facecolor='white', metadata={'Creator': 'AXA architecture renderer'})
    plt.close(fig)


if __name__ == '__main__':
    render()
