"""Build the portfolio site into ../docs (served by GitHub Pages from main/docs).

Each page body is an HTML fragment in content/<slug>.html; this script wraps it in the shared header, nav and footer,
copies style.css and the figures, and writes docs/<slug>.html.
    ../.conda/bin/python portfolio/build_site.py
"""
import shutil
from pathlib import Path

HERE = Path(__file__).parent
DOCS = HERE.parent / 'docs'
REPO = 'https://github.com/wangzijun000/COMP2026'

PAGES = [  # slug, nav label, <title>, hero kicker, hero title, hero lede
    ('index', 'Home', 'Three machine-learning methods for statistical physics',
     'Wang Zijun · COMP2026 Computational Physics · Portfolio',
     'Three machine-learning methods for statistical physics',
     'In these three projects, I explored how machine learning can help solve problems in statistical physics, '
     'and how to use physics to check what a machine has learned.'),
    ('trap-dragging', 'Trap dragging', 'Optimal trap dragging',
     'Project 1 · Reinforcement learning',
     'Dragging a Brownian bead',
     'Imagine using a laser to move a microscopic bead through water, a fixed distance in a fixed time. How '
     'should you move the laser to minimize the work done? Would it help to track the bead along the way, and '
     'what changes when the trap is not harmonic?'),
    ('boltzmann-generator', 'Boltzmann generator', 'Boltzmann generator',
     'Project 2 · Generative models',
     'Can a normalizing flow give free energies we can trust?',
     'A particle moving in a double-well potential can remain trapped in one well throughout a simulation. Can '
     'we use a generative model to sample both wells, determine which one the particle prefers at equilibrium, '
     'and estimate how reliable our answer is?'),
    ('ising-snapshots', 'Ising snapshots', 'Quantum Ising snapshots',
     'Project 3 · Unsupervised learning',
     'How much of a quantum phase transition can PCA read from snapshots?',
     'A quantum simulator can measure every spin in a magnet at once, and each time it returns a row of up and '
     'down spins. If you collected thousands of these snapshots, could you discover a phase transition without '
     'knowing beforehand what to look for? And what would they show after the magnet is suddenly knocked out of '
     'equilibrium?'),
    ('workflow', 'How I worked', 'How I worked with agents',
     'Method',
     'How I worked with coding agents',
     'Coding agents made it possible for me to take on more ambitious physics problems. They also raised a '
     'question I kept returning to all semester: how do I know whether a calculation I did not write entirely '
     'myself is correct?'),
]

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Wang Zijun</title>
<link rel="stylesheet" href="style.css">
<script>
window.MathJax = {{ tex: {{ inlineMath: [['$', '$'], ['\\\\(', '\\\\)']] }}, svg: {{ fontCache: 'global' }} }};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
</head>
<body>
<header class="topbar"><div class="inner">
  <a class="brand" href="index.html">Wang Zijun · Portfolio</a>
  <nav>{nav}</nav>
</div></header>
<section class="hero"><div class="inner">
  <p class="kicker">{kicker}</p>
  <h1>{hero}</h1>
  <p class="lede">{lede}</p>
  {meta}
</div></section>
<main>
{body}
{pager}
</main>
<footer><div class="inner">
  Wang Zijun · COMP2026 Computational Physics, Fall 2026 ·
  code and notebooks on <a href="{repo}">GitHub</a>
</div></footer>
</body>
</html>
"""


def build():
    DOCS.mkdir(exist_ok=True)
    (DOCS / '.nojekyll').touch()
    shutil.copy(HERE / 'style.css', DOCS / 'style.css')
    if (HERE / 'fig').exists():
        shutil.copytree(HERE / 'fig', DOCS / 'fig', dirs_exist_ok=True)
    if (HERE / 'files').exists():
        shutil.copytree(HERE / 'files', DOCS / 'files', dirs_exist_ok=True)
    projects = [p for p in PAGES if p[0] not in ('index', 'workflow')]
    for i, (slug, label, title, kicker, hero, lede) in enumerate(PAGES):
        nav = ''.join(f'<a href="{s}.html"{" class=active" if s == slug else ""}>{l}</a>' for s, l, *_ in PAGES)
        body = (HERE / 'content' / f'{slug}.html').read_text()
        meta = ''
        pager = ''
        if slug not in ('index', 'workflow'):
            j = [p[0] for p in projects].index(slug)
            prev = projects[j - 1] if j > 0 else None
            nxt = projects[j + 1] if j + 1 < len(projects) else ('workflow', 'How I worked')
            pager = ('<div class="pager">'
                     + (f'<a href="{prev[0]}.html">← {prev[1]}</a>' if prev else '<a href="index.html">← Home</a>')
                     + f'<a href="{nxt[0]}.html">{nxt[1]} →</a></div>')
        page = TEMPLATE.format(title=title, nav=nav, kicker=kicker, hero=hero, lede=lede, meta=meta,
                               body=body, pager=pager, repo=REPO)
        (DOCS / f'{slug}.html').write_text(page)
    print('built', ', '.join(p[0] for p in PAGES), '->', DOCS)


if __name__ == '__main__':
    build()
