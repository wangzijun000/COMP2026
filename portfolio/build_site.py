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
     'Can reinforcement learning find an optimal protocol, a generative model recover free energies, and PCA '
     'identify a quantum phase transition? In each project, I used independent physics calculations to test what '
     'the algorithm learned.'),
    ('trap-dragging', 'Trap dragging', 'Optimal trap dragging',
     'Project 1 · Reinforcement learning',
     'Dragging a Brownian bead: what reinforcement learning finds, and what changes when the trap is not harmonic',
     'Move an optical trap a fixed distance in a fixed time while wasting as little work as possible. An agent '
     'that sees only the work it paid recovers more than 99.5% of the possible saving, and letting it watch the '
     'bead lowers the work further. In stiffer and softer traps, where there is no closed form, the textbook '
     'protocol can do worse than constant speed while the agent still gets 98–99% of the saving. Watching the '
     'bead is worth most in the stiffest trap, the opposite of my prediction.'),
    ('boltzmann-generator', 'Boltzmann generator', 'Boltzmann generator',
     'Project 2 · Generative models',
     'Can a normalizing flow give free energies we can trust?',
     r'A particle in a double well rarely crosses its $8\,k_BT$ barrier: after 20 relaxation times only about 3% '
     'of walkers started in well A have reached B. A normalizing flow samples both wells at once, and because its '
     'density is exact, its samples can be reweighted to give the free-energy difference, at its training '
     "temperature and away from it. The flow's own error bars cannot be trusted, because its importance weights "
     'have infinite variance. Drawing 5% of the samples from a broad Gaussian repairs them in two dimensions; '
     r'over 100 runs per setting, the error bar on $\Delta F$ holds up to 16 dimensions and nothing holds at 32.'),
    ('ising-snapshots', 'Ising snapshots', 'Quantum Ising snapshots',
     'Project 3 · Unsupervised learning',
     'How much of a quantum phase transition can PCA read from snapshots?',
     'PCA on measurement snapshots of the transverse-field Ising chain recovers the magnetization, because '
     'translation symmetry fixes the Fourier basis and ferromagnetic correlations make the uniform mode dominant. '
     'The Binder cumulant, a four-point quantity PCA cannot see, locates the critical field. After a quench from '
     'a ferromagnetic cat state across the critical field, the fraction of fully polarized snapshots is the '
     'Loschmidt echo. Its rate function develops cusps only in the thermodynamic limit, and resolving the first '
     'one on longer chains takes exponentially many snapshots.'),
    ('workflow', 'How I worked', 'How I worked with agents',
     'Method',
     'How I worked with coding agents',
     'Plan in a markdown file, write the prediction before running, and do not trust a number until an independent '
     'calculation agrees with it.'),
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
