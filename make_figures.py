"""
Draws the six flowcharts used in the dissertation, into figures/.

These are diagrams drawn for the dissertation, not experimental output; the
experimental figures come from analyse_results.py. This file merges three
earlier plotting scripts, and running it overwrites the files of the same name
in figures/.

Usage: cd "final code" && python3 make_figures.py
"""

# from make_figs.py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams['font.family'] = 'DejaVu Sans'

BOX  = dict(fc='#f2f2f2', ec='#333333', lw=1.2)
HILO = dict(fc='#e0e0e0', ec='#000000', lw=1.8)
NOTE = dict(fc='#ffffff', ec='#888888', lw=0.9)

def box(ax, x, y, w, h, text, style=BOX, fs=9, weight='normal', style_bx='round,pad=0.02'):
    p = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle=style_bx, **style)
    ax.add_patch(p)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, weight=weight, linespacing=1.5)
    return (x, y, w, h)

def diamond(ax, x, y, w, h, text, fs=9):
    ax.add_patch(Polygon([[x, y+h/2], [x+w/2, y], [x, y-h/2], [x-w/2, y]],
                         closed=True, fc='#f2f2f2', ec='#333333', lw=1.2))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, linespacing=1.5)

def arrow(ax, p0, p1, text=None, fs=8, rad=0.0, ha='left', dx=0.06):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=13,
                                 lw=1.1, color='#333333',
                                 connectionstyle='arc3,rad=%s' % rad,
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text((p0[0]+p1[0])/2 + dx, (p0[1]+p1[1])/2, text, fontsize=fs,
                ha=ha, va='center', color='#333333')

def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis('off')
    return fig, ax

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print('  wrote', name)

# Figure 4.1
fig, ax = canvas(8.2, 5.4, (0, 10), (0, 7.2))
layers = [
    (6, 'Layer 6', 'reporting.py', 'reports and convergence data'),
    (5, 'Layer 5', 'metaheuristics.py  evolutionary.py  lns.py  swarm.py',
        'IIA, SA, GA, IGA, IGA-Fixed, LNS, ALNS, ABC, HS'),
    (4, 'Layer 4', 'neighbourhood.py   termination.py   budget.py',
        'how a solution is modified, when to stop, effort used'),
    (3, 'Layer 3', 'constructive.py', 'how the first solution is built'),
    (2, 'Layer 2', 'fitness.py', 'what a solution is worth'),
    (1, 'Layer 1', 'instance.py', 'what the problem and a solution are'),
]
for i, (n, lab, mods, role) in enumerate(layers):
    y = 6.4 - i * 1.0
    box(ax, 5.3, y, 8.0, 0.82,
        '%s        %s\n%s' % (lab, mods, role), fs=8.6)
ax.annotate('', xy=(0.75, 1.55), xytext=(0.75, 6.35),
            arrowprops=dict(arrowstyle='-|>', lw=1.3, color='#333333'))
ax.text(0.45, 4.0, 'depends only on the layers below', rotation=90,
        ha='center', va='center', fontsize=8.5, color='#333333')
ax.text(5.3, 0.55, 'Layers 1 to 3 define the problem.  Layers 4 to 6 define how it is solved.',
        ha='center', va='center', fontsize=8.5, style='italic')
save(fig, 'fig_architecture.png')

# Figure 5.1
fig, ax = canvas(6.6, 8.6, (0, 10), (0, 12.6))
W, H, X = 6.4, 0.95, 5.0
ys = [11.7, 10.4, 8.9, 7.6, 6.3, 5.0, 3.4, 1.5]
box(ax, X, ys[0], 5.0, 0.7, 'start', fs=9, style_bx='round,pad=0.02')
box(ax, X, ys[1], W, 1.05,
    'build initial population\n50 individuals, GreedyBestOfSubset(15)', fs=9)
box(ax, X, ys[2], W, H, '1.  roulette selection\nprobability proportional to 1 / penalty', fs=9)
box(ax, X, ys[3], W, H, '2.  single-point crossover\napplied with probability 0.6', fs=9)
box(ax, X, ys[4], W, H, '3.  mutation\nRelocate, applied with probability 0.1', fs=9)
box(ax, X, ys[5], W, H, '4.  elitism\nreplace worst with best found so far', fs=9)
diamond(ax, X, ys[6], 5.6, 1.5, '500,000 evaluations\nconsumed?', fs=9)
box(ax, X, ys[7], 5.4, 0.8, 'return best solution found', fs=9)
for a, b in zip(ys[:-2], ys[1:-1]):
    arrow(ax, (X, a - 0.5), (X, b + 0.55))
arrow(ax, (X, ys[6] - 0.75), (X, ys[7] + 0.4), 'yes', dx=0.15)
ax.add_patch(FancyArrowPatch((X - 2.8, ys[6]), (X - 4.3, ys[6]),
                             arrowstyle='-', lw=1.1, color='#333333'))
ax.add_patch(FancyArrowPatch((X - 4.3, ys[6]), (X - 4.3, ys[2]),
                             arrowstyle='-', lw=1.1, color='#333333'))
ax.add_patch(FancyArrowPatch((X - 4.3, ys[2]), (X - 3.2, ys[2]),
                             arrowstyle='-|>', mutation_scale=13, lw=1.1, color='#333333'))
ax.text(X - 3.0, ys[6] + 0.3, 'no', fontsize=8.5, ha='center')
ax.text(X - 4.15, (ys[2] + ys[6]) / 2, 'one generation', rotation=90,
        ha='center', va='center', fontsize=8.5, style='italic')
save(fig, 'fig_ga_loop.png')

# Figure 5.2
fig, ax = canvas(7.6, 9.2, (0, 11), (0, 13.4))
X, W, H = 4.9, 6.6, 1.0
ys = [12.5, 11.2, 9.7, 8.3, 7.0, 5.6, 4.2, 2.5, 1.0]
box(ax, X, ys[0], 5.0, 0.7, 'start')
box(ax, X, ys[1], W, 1.05,
    'build initial population\n50 individuals, GreedyBestOfSubset(15)')
box(ax, X, ys[2], W, H, '1.  rank-based selection\nsort by penalty; copy the best two forward', HILO)
box(ax, X, ys[3], W, H, '2.  competitive crossover\nfive crossings per parent pair, up to ten children', HILO)
box(ax, X, ys[4], W, H, '3.  mutation\nRelocate, applied with probability 0.1')
box(ax, X, ys[5], W, H, '4.  Boltzmann acceptance\naccept child with probability exp(-k (Ea - Eb) / Ep)', HILO)
box(ax, X, ys[6], W, H, '5.  elitism\nreplace worst with best found so far')
diamond(ax, X, ys[7], 5.6, 1.5, '500,000 evaluations\nconsumed?')
box(ax, X, ys[8], 5.4, 0.8, 'return best solution found')
for a, b in zip(ys[:-2], ys[1:-1]):
    arrow(ax, (X, a - 0.52), (X, b + 0.55))
arrow(ax, (X, ys[7] - 0.75), (X, ys[8] + 0.4), 'yes', dx=0.15)
ax.add_patch(FancyArrowPatch((X - 3.3, ys[7]), (X - 4.5, ys[7]), arrowstyle='-', lw=1.1, color='#333333'))
ax.add_patch(FancyArrowPatch((X - 4.5, ys[7]), (X - 4.5, ys[2]), arrowstyle='-', lw=1.1, color='#333333'))
ax.add_patch(FancyArrowPatch((X - 4.5, ys[2]), (X - 3.3, ys[2]), arrowstyle='-|>',
                             mutation_scale=13, lw=1.1, color='#333333'))
ax.text(X - 3.6, ys[7] + 0.3, 'no', fontsize=8.5, ha='center')
ax.text(9.4, ys[2], 'Improvement 2', fontsize=8, ha='center', va='center', rotation=90)
ax.text(9.4, ys[3], 'Improvement 3', fontsize=8, ha='center', va='center', rotation=90)
ax.text(9.4, ys[5], 'Improvement 4', fontsize=8, ha='center', va='center', rotation=90)
box(ax, X, 0.05, 9.6, 0.62,
    'Improvement 1, a self-adaptive fitness function, is described by Zhang but is not\n'
    'implemented in the released source; it is therefore not implemented here either.',
    NOTE, fs=8)
save(fig, 'fig_iga_loop.png')

# Figure 5.3
fig, ax = canvas(7.0, 8.4, (0, 10), (0, 12.0))
X, W, H = 5.0, 6.8, 1.0
ys = [11.2, 9.9, 8.5, 7.1, 5.6, 4.1, 2.6, 1.0]
box(ax, X, ys[0], 5.0, 0.7, 'start')
box(ax, X, ys[1], W, 1.0, 'initial solution\nGreedyBestOfSubset(15)')
box(ax, X, ys[2], W, H, 'destroy\nremove 0.6 to 3 per cent of entities,\none of four removal operators', fs=8.8)
box(ax, X, ys[3], W, H, 'repair\nreinsert them, greedy or regret,\nbest of 15 candidate rooms', fs=8.8)
diamond(ax, X, ys[4], 5.8, 1.5, 'new penalty lower\nthan current?', fs=8.8)
box(ax, X, ys[5], W, 1.0,
    'accept anyway with probability exp(-delta / T),\notherwise discard and keep the current solution', fs=8.8)
box(ax, X, ys[6], W, 0.85, 'cool the temperature:  T = 0.995 T', fs=8.8)
diamond(ax, X, ys[7] + 0.15, 5.6, 1.4, '500,000 evaluations\nconsumed?', fs=8.8)
for a, b in zip(ys[:4], ys[1:5]):
    arrow(ax, (X, a - 0.52), (X, b + 0.55))
arrow(ax, (X, ys[4] - 0.75), (X, ys[5] + 0.5), 'no', dx=0.15)
arrow(ax, (X, ys[5] - 0.5), (X, ys[6] + 0.43))
arrow(ax, (X, ys[6] - 0.43), (X, ys[7] + 0.85))
ax.add_patch(FancyArrowPatch((X + 2.9, ys[4]), (X + 4.4, ys[4]), arrowstyle='-', lw=1.1, color='#333333'))
ax.add_patch(FancyArrowPatch((X + 4.4, ys[4]), (X + 4.4, ys[6]), arrowstyle='-', lw=1.1, color='#333333'))
ax.add_patch(FancyArrowPatch((X + 4.4, ys[6]), (X + 3.5, ys[6]), arrowstyle='-|>',
                             mutation_scale=13, lw=1.1, color='#333333'))
ax.text(X + 3.6, ys[4] + 0.3, 'yes, accept', fontsize=8.5, ha='center')
ax.add_patch(FancyArrowPatch((X - 3.0, ys[7] + 0.15), (X - 4.5, ys[7] + 0.15),
                             arrowstyle='-', lw=1.1, color='#333333'))
ax.add_patch(FancyArrowPatch((X - 4.5, ys[7] + 0.15), (X - 4.5, ys[2]), arrowstyle='-', lw=1.1, color='#333333'))
ax.add_patch(FancyArrowPatch((X - 4.5, ys[2]), (X - 3.4, ys[2]), arrowstyle='-|>',
                             mutation_scale=13, lw=1.1, color='#333333'))
ax.text(X - 3.4, ys[7] + 0.5, 'no', fontsize=8.5, ha='center')
ax.text(9.6, ys[2], 'ALNS additionally updates the operator weights here',
        fontsize=8, rotation=90, ha='center', va='center', color='#444444')
save(fig, 'fig_lns_loop.png')

# Figure 6.1
fig, ax = canvas(7.4, 7.4, (0, 11), (0, 10.6))
X, W = 4.6, 7.0
ys = [9.9, 8.6, 7.2, 5.8, 4.4, 2.9, 1.3]
box(ax, X, ys[0], 5.2, 0.7, 'start of one run')
box(ax, X, ys[1], W, 0.85, 'reset the evaluation counter to zero')
box(ax, X, ys[2], W, 0.95, 'seed the generators with run_index\nbuild the initial solution', HILO)
box(ax, X, ys[3], W, 0.95, 'seed the generators with\nrun_index x 100 + algorithm_index', HILO)
box(ax, X, ys[4], W, 0.95, 'run the algorithm until the counter\nreaches 500,000 evaluations')
box(ax, X, ys[5], W, 1.0,
    'record penalty, feasibility, iterations,\nevaluations consumed and elapsed time', fs=8.8)
box(ax, X, ys[6], W, 0.85, 'append the row to the results file and flush to disk', fs=8.8)
for a, b in zip(ys[:-1], ys[1:]):
    arrow(ax, (X, a - 0.46), (X, b + 0.5))
ax.text(9.0, ys[2], 'depends only on the run index, so every\n'
                    'algorithm in this run starts from the same point',
        fontsize=7.8, ha='center', va='center', color='#444444')
ax.text(9.0, ys[3], 'differs per algorithm, so the algorithms\n'
                    'do not share a random number stream',
        fontsize=7.8, ha='center', va='center', color='#444444')
ax.text(9.0, ys[2] + 0.0, '', fontsize=1)
box(ax, X, 0.15, 9.4, 0.6,
    'The cost of building the initial solution is charged against the same 500,000 evaluations.',
    NOTE, fs=8)
save(fig, 'fig_experiment_run.png')

print('done')

# from make_figs2.py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
plt.rcParams['font.family'] = 'DejaVu Sans'
BOX  = dict(fc='#f2f2f2', ec='#333333', lw=1.2)
HILO = dict(fc='#dcdcdc', ec='#000000', lw=1.8)
NOTE = dict(fc='#ffffff', ec='#888888', lw=0.9)

def box(ax, x, y, w, h, text, style=BOX, fs=9):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle='round,pad=0.02', **style))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, linespacing=1.5)

def diamond(ax, x, y, w, h, text, fs=9):
    ax.add_patch(Polygon([[x,y+h/2],[x+w/2,y],[x,y-h/2],[x-w/2,y]], closed=True,
                         fc='#f2f2f2', ec='#333333', lw=1.2))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, linespacing=1.5)

def arr(ax, p0, p1, text=None, dx=0.15, fs=8.5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=13,
                                 lw=1.1, color='#333333'))
    if text:
        ax.text((p0[0]+p1[0])/2+dx, (p0[1]+p1[1])/2, text, fontsize=fs, ha='left', va='center')

def line(ax, p0, p1, head=False):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>' if head else '-',
                                 mutation_scale=13, lw=1.1, color='#333333'))

def canvas(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.axis('off')
    return fig, ax

def save(fig, n):
    fig.savefig(os.path.join(OUT, n), dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig); print('  wrote', n)

# Figure 5.2 IGA
fig, ax = canvas(7.2, 9.4, (0, 10), (0, 13.6))
X, W, H = 5.0, 7.6, 1.05
ys = [12.7, 11.4, 9.9, 8.4, 7.0, 5.5, 4.1, 2.4, 0.95]
box(ax, X, ys[0], 5.0, 0.7, 'start')
box(ax, X, ys[1], W, 1.05, 'build initial population\n50 individuals, GreedyBestOfSubset(15)')
box(ax, X, ys[2], W, H, '1.  rank-based selection   [Improvement 2]\nsort by penalty; copy the best two forward', HILO)
box(ax, X, ys[3], W, H, '2.  competitive crossover   [Improvement 3]\nfive crossings per parent pair, up to ten children', HILO)
box(ax, X, ys[4], W, H, '3.  mutation\nRelocate, applied with probability 0.1')
box(ax, X, ys[5], W, H, '4.  Boltzmann acceptance   [Improvement 4]\naccept a child with probability exp(-k (Ea - Eb) / Ep)', HILO)
box(ax, X, ys[6], W, H, '5.  elitism\nreplace worst with best found so far')
diamond(ax, X, ys[7], 5.6, 1.5, '500,000 evaluations\nconsumed?')
box(ax, X, ys[8], 5.4, 0.8, 'return best solution found')
for a, b in zip(ys[:-2], ys[1:-1]):
    arr(ax, (X, a-0.53), (X, b+0.56))
arr(ax, (X, ys[7]-0.75), (X, ys[8]+0.4), 'yes')
line(ax, (X-2.8, ys[7]), (X-4.6, ys[7]))
line(ax, (X-4.6, ys[7]), (X-4.6, ys[2]))
line(ax, (X-4.6, ys[2]), (X-3.8, ys[2]), head=True)
ax.text(X-3.4, ys[7]+0.32, 'no', fontsize=8.5, ha='center')
ax.text(X-4.45, (ys[2]+ys[7])/2, 'one generation', rotation=90, ha='center',
        va='center', fontsize=8.5, style='italic')
box(ax, X, 0.02, 9.8, 0.62,
    'Improvement 1, a self-adaptive fitness function, is described by Zhang but is not implemented\n'
    'in the released source; it is therefore not implemented here either.', NOTE, fs=8)
save(fig, 'fig_iga_loop.png')

# Figure 5.3 LNS
fig, ax = canvas(7.2, 9.4, (0, 10), (0, 13.4))
X, W = 5.0, 7.4
ys = [12.6, 11.3, 9.85, 8.35, 6.85, 5.35, 3.95, 2.35, 0.95]
box(ax, X, ys[0], 5.0, 0.7, 'start')
box(ax, X, ys[1], W, 1.0, 'initial solution\nGreedyBestOfSubset(15)')
box(ax, X, ys[2], W, 1.1, 'destroy\nremove 0.6 to 3 per cent of the entities,\nchosen by one of four removal operators', fs=8.8)
box(ax, X, ys[3], W, 1.1, 'repair\nreinsert them, greedy or regret,\nbest of 15 candidate rooms', fs=8.8)
diamond(ax, X, ys[4], 5.8, 1.5, 'new penalty lower\nthan the current one?', fs=8.8)
box(ax, X, ys[5], W, 1.0,
    'accept anyway with probability exp(-delta / T),\notherwise discard and keep the current solution', fs=8.8)
box(ax, X, ys[6], W, 0.85, 'cool the temperature:   T = 0.995 T', fs=8.8)
diamond(ax, X, ys[7], 5.6, 1.45, '500,000 evaluations\nconsumed?', fs=8.8)
box(ax, X, ys[8], 5.4, 0.8, 'return best solution found', fs=9)
arr(ax, (X, ys[0]-0.35), (X, ys[1]+0.55))
arr(ax, (X, ys[1]-0.5),  (X, ys[2]+0.6))
arr(ax, (X, ys[2]-0.55), (X, ys[3]+0.6))
arr(ax, (X, ys[3]-0.55), (X, ys[4]+0.78))
arr(ax, (X, ys[4]-0.75), (X, ys[5]+0.5), 'no')
arr(ax, (X, ys[5]-0.5),  (X, ys[6]+0.43))
arr(ax, (X, ys[6]-0.43), (X, ys[7]+0.75))
arr(ax, (X, ys[7]-0.73), (X, ys[8]+0.4), 'yes')
line(ax, (X+2.9, ys[4]), (X+4.5, ys[4]))
line(ax, (X+4.5, ys[4]), (X+4.5, ys[6]))
line(ax, (X+4.5, ys[6]), (X+3.75, ys[6]), head=True)
ax.text(X+3.6, ys[4]+0.32, 'yes, accept', fontsize=8.5, ha='center')
line(ax, (X-2.8, ys[7]), (X-4.6, ys[7]))
line(ax, (X-4.6, ys[7]), (X-4.6, ys[2]))
line(ax, (X-4.6, ys[2]), (X-3.75, ys[2]), head=True)
ax.text(X-3.4, ys[7]+0.32, 'no', fontsize=8.5, ha='center')
ax.text(X-4.45, (ys[2]+ys[7])/2, 'one iteration', rotation=90, ha='center',
        va='center', fontsize=8.5, style='italic')
box(ax, X, 0.02, 9.6, 0.62,
    'The adaptive variant, ALNS, differs in one respect only: after each iteration it updates the\n'
    'selection weights of the destroy and repair operators from the outcome just observed.', NOTE, fs=8)
save(fig, 'fig_lns_loop.png')

# Figure 6.1 one run
fig, ax = canvas(7.0, 7.6, (0, 10), (0, 10.4))
X, W = 5.0, 8.6
ys = [9.7, 8.5, 7.1, 5.65, 4.3, 2.95, 1.65]
box(ax, X, ys[0], 5.4, 0.7, 'start of one run')
box(ax, X, ys[1], W, 0.8, 'reset the evaluation counter to zero')
box(ax, X, ys[2], W, 1.25,
    'seed both random number generators with run_index,\nthen build the initial solution\n'
    '(the seed depends on the run alone, so every algorithm in this run starts from the same point)',
    HILO, fs=8.5)
box(ax, X, ys[3], W, 1.15,
    'reseed with run_index x 100 + algorithm_index\n'
    '(this seed differs per algorithm, so no two algorithms share a random number stream)',
    HILO, fs=8.5)
box(ax, X, ys[4], W, 0.9, 'run the algorithm until the counter reaches 500,000 evaluations', fs=8.8)
box(ax, X, ys[5], W, 0.95,
    'record penalty, feasibility, iterations,\nevaluations consumed and elapsed time', fs=8.8)
box(ax, X, ys[6], W, 0.8, 'append the row to the results file and flush it to disk', fs=8.8)
for a, b, ha_, hb in zip(ys[:-1], ys[1:], [0.35,0.4,0.63,0.58,0.45,0.48], [0.4,0.63,0.58,0.45,0.48,0.4]):
    arr(ax, (X, a-ha_), (X, b+hb))
box(ax, X, 0.55, 9.6, 0.6,
    'The cost of building the initial solution is charged against the same 500,000 evaluations.',
    NOTE, fs=8)
save(fig, 'fig_experiment_run.png')
print('done')

# from make_fig61.py
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
plt.rcParams['font.family']='DejaVu Sans'
BOX=dict(fc='#f2f2f2',ec='#333333',lw=1.2); HILO=dict(fc='#dcdcdc',ec='#000000',lw=1.8)
NOTE=dict(fc='#ffffff',ec='#888888',lw=0.9)
def box(ax,x,y,w,h,t,s=BOX,fs=9):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.02',**s))
    ax.text(x,y,t,ha='center',va='center',fontsize=fs,linespacing=1.5)
def arr(ax,p0,p1):
    ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='-|>',mutation_scale=13,lw=1.1,color='#333333'))
fig,ax=plt.subplots(figsize=(7.0,7.8)); ax.set_xlim(0,10); ax.set_ylim(0,11.2); ax.axis('off')
X,W=5.0,7.8
specs=[(10.6,0.7,5.4,'start of one run',BOX,9),
       (9.4,0.8,W,'reset the evaluation counter to zero',BOX,9),
       (7.85,1.65,W,'seed both random number generators with run_index,\n'
                    'then build the initial solution\n\n'
                    '(the seed depends on the run alone, so every algorithm\n'
                    'in this run starts from the same point)',HILO,8.6),
       (5.95,1.45,W,'reseed with run_index x 100 + algorithm_index\n\n'
                    '(this seed differs per algorithm, so no two algorithms\n'
                    'share a random number stream)',HILO,8.6),
       (4.35,0.85,W,'run the algorithm until the counter reaches 500,000 evaluations',BOX,8.8),
       (2.95,0.95,W,'record penalty, feasibility, iterations,\nevaluations consumed and elapsed time',BOX,8.8),
       (1.65,0.8,W,'append the row to the results file and flush it to disk',BOX,8.8)]
for y,h,w,t,s,fs in specs: box(ax,X,y,w,h,t,s,fs)
for (y0,h0,*_),(y1,h1,*_) in zip(specs[:-1],specs[1:]):
    arr(ax,(X,y0-h0/2),(X,y1+h1/2))
box(ax,X,0.42,9.6,0.6,
    'The cost of building the initial solution is charged against the same 500,000 evaluations.',NOTE,8)
fig.savefig(os.path.join(OUT,'fig_experiment_run.png'),dpi=200,bbox_inches='tight',facecolor='white')
print('wrote fig_experiment_run.png')


# Figure 7.3: population diversity.
# The data is experiment_results/analysis/diversity.csv, written by
# measure_diversity.py. Below 0.001 the axis is linear (symlog), so that an
# exact zero is visible.
def _make_diversity():
    import csv, collections
    import numpy as np
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'experiment_results', 'analysis', 'diversity.csv')
    rows = list(csv.DictReader(open(src)))
    for r in rows:
        r['evaluations'] = int(r['evaluations']); r['diversity'] = float(r['diversity'])
    insts = ['nott', 's000_v000']
    algs = ['GA', 'IGA', 'IGA-PenOnly', 'IGA-NormOnly', 'IGA-Fixed']
    style = {'GA': ('#888888', '-'), 'IGA': ('#1f77b4', '-'), 'IGA-PenOnly': ('#2ca02c', '-'),
             'IGA-NormOnly': ('#d62728', '--'), 'IGA-Fixed': ('#9467bd', '--')}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, inst in zip(axes, insts):
        for a in algs:
            # the three runs are averaged on the nearest evaluation-count grid
            runs = collections.defaultdict(list)
            for r in rows:
                if r['instance'] == inst and r['algorithm'] == a:
                    runs[r['run']].append((r['evaluations'], r['diversity']))
            if not runs:
                continue
            grid = np.linspace(min(v[0] for s in runs.values() for v in s),
                               max(v[0] for s in runs.values() for v in s), 400)
            ys = []
            for s in runs.values():
                s.sort()
                ys.append(np.interp(grid, [v[0] for v in s], [v[1] for v in s]))
            c, ls = style[a]
            ax.plot(grid, np.mean(ys, axis=0), color=c, linestyle=ls, linewidth=1.6, label=a)
        ax.set_yscale('symlog', linthresh=0.001)
        ax.set_xlabel('Solution evaluations')
        ax.set_title(inst)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Mean pairwise normalised Hamming distance')
    axes[0].legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_diversity.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  wrote fig_diversity.png')


_make_diversity()
print('all six figures written to figures/')
