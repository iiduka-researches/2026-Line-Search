"""Figure fig:toy uses one row, panels (i) and (ii) share the y-range, and panel (iv) shows all line-search runs. Readability variants of fig:toy (sigma = 0.1, s01/). dataviz: <= 6 series per panel (small multiples), color fixed per entity,
solid lines (dash only to pair the two windows), direct end labels in text ink, legend kept."""
import json, numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5, 'legend.fontsize': 6.3, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 6.5, 'lines.linewidth': 0.5, 'pdf.fonttype': 42, 'axes.edgecolor': '#999999',
                     'axes.linewidth': 0.6, 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.labelcolor': '#191919'})
from pathlib import Path
BASE = Path(__file__).resolve().parent
P = str(BASE / 'results' / 'c105_'); L = json.load(open(P+'ls.json')); Q = list(L['Q']); N = json.load(open(P+'nols.json'))
E = {c: json.load(open(P+c+'.json')) for c in ['zero', 'geo', 'prev', 'winc', 'winc2']}
def ser(D, i): return np.array(D['k']), {kk: np.array(D[kk], float)[:, i] for kk in ['gA', 'gN', 'nu']}
S = {'a': (r'(a) $\eta_k=0$', '#f2a600', '-', *ser(E['zero'], 0)), 'b': (r'(b) $\beta\omega^j$', '#ee7fac', '-', *ser(E['geo'], 0)),
     'c1': (r'(c) $\beta/j$', '#6a4ce2', '-', *ser(L, Q.index(1.0))), 'c75': (r'(c) $\beta/j^{0.75}$', '#008a17', '-', *ser(L, Q.index(0.75))),
     'd': (r'(d) $\beta/\sqrt{j}$', '#00b894', '-', *ser(L, Q.index(0.5))), 'dp': (r"(d$'$) $\beta/j^{0.25}$", '#f47230', '-', *ser(L, Q.index(0.25))),
     'e': (r'(e) $\beta$', '#257de0', '-', *ser(L, Q.index(0.0))), 'f': (r'(f) $\alpha_{k-1}$', '#191919', '-', *ser(E['prev'], 0)),
     'w4': (r'$\beta/j$, window $[10^{-4}, 0.2]$', '#ec4647', '-', *ser(E['winc'], 0)), 'w2': (r'$\beta/j$, window $[10^{-2}, 0.2]$', '#ec4647', (0, (4, 1.6)), *ser(E['winc2'], 0)),
     'nols': (r'no line search, $\beta/j$', '#8c8c8c', '-', *ser(N, Q.index(1.0)))}
SHORT = {'a': '(a)', 'b': '(b)', 'c1': r'$\beta/j$', 'c75': r'$\beta/j^{0.75}$', 'd': '(d)', 'dp': "(d$'$)", 'e': '(e)', 'f': '(f)', 'w4': r'$[10^{-4}, 0.2]$', 'w2': r'$[10^{-2}, 0.2]$', 'nols': 'no LS'}
def draw(ax, keys, y, log=True, lab=False, floor=1e-26):
    for kk in keys:
        name, col, ls, k, d = S[kk]; v = d[y]
        if y == 'nu': v = np.where((v > 0) & (d['gA'] > 1e-14), v, np.nan)
        (ax.loglog if log else ax.semilogx)(k, np.maximum(v, floor) if log else v, color=col, ls=ls, label=name, lw=0.5, zorder=1 if kk == 'f' else 2)   # (f) black drawn behind the others
    ax.grid(color='#e6e6e6', lw=0.5); ax.set_xlabel('iteration $k$'); ax.set_xlim(1, max(L['k']))
def leg(ax, **kw): ax.legend(frameon=False, handlelength=1.8, labelspacing=0.25, borderaxespad=0.2, **kw)
GA = r'$\mathbb{E}[\|\nabla\mathcal{L}_{\mathrm{adv}}(\mathbf{x}_k)\|^2]$'; GN = r'$\mathbb{E}[\|\nabla\mathcal{L}_N(\mathbf{x}_k)\|^2]$'
v = sys.argv[1] if len(sys.argv) > 1 else 'D'
if v in ('A', 'B', 'C'):
    LOGN = v == 'C'; v0 = v; v = 'A' if v == 'C' else v
    fig, ax = (plt.subplots(2, 2, figsize=(6.3, 4.4), constrained_layout=True) if v == 'A' else plt.subplots(1, 4, figsize=(7.0, 2.4), constrained_layout=True))
    ax = ax.ravel()
    draw(ax[0], ['a', 'b', 'c1', 'c75', 'd', 'dp'], 'gA'); ax[0].set_title('(i) ' + GA + ': bound vanishes'); ax[0].set_ylim(1e-26, 1e2); ax[0].set_yticks([1e-24, 1e-16, 1e-8, 1e0])
    draw(ax[1], ['e', 'f', 'w4', 'w2'], 'gA'); ax[1].set_title('(ii) ' + GA + ': step-sizes bounded below'); ax[1].set_ylim(1e-26, 1e2); ax[1].set_yticks([1e-24, 1e-16, 1e-8, 1e0])
    draw(ax[2], ['c1', 'w4', 'w2', 'nols'], 'gN', log=LOGN); ax[2].axhline(0.0116, color='#bdbdbd', lw=0.7, ls=':'); ax[2].set_ylim(*((1e-7, 1e-1) if LOGN else (0, 0.032))); ax[2].set_title('(iii) ' + GN)
    ax[2].annotate(r'$\|\nabla\mathcal{L}_N(\mathbf{c})\|^2$', (3e4, 0.0116 if not LOGN else 0.02), xytext=(0, 3), textcoords='offset points', fontsize=6, color='#666666', ha='center')
    draw(ax[3], ['a', 'b', 'c1', 'c75', 'd', 'dp', 'e', 'f', 'w4', 'w2'], 'nu', log=False); ax[3].set_ylim(0, 0.35); ax[3].set_title(r'(iv) $\hat{\nu}_k$')
    if v == 'A':
        leg(ax[0], loc='lower left', ncol=2); leg(ax[1], loc='lower left'); leg(ax[2], loc='upper right' if not LOGN else 'lower left'); leg(ax[3], loc='upper right', ncol=2)
    else:
        for a_ in ax: a_.set_title(a_.get_title().replace(': bound vanishes', '').replace(': step-sizes bounded below', ''))
        h, l = [], []
        for a_ in ax:
            hh, ll = a_.get_legend_handles_labels()
            for x, y_ in zip(hh, ll):
                if y_ not in l: h.append(x); l.append(y_)
        fig.legend(h, l, loc='outside lower center', ncol=6, frameon=False, handlelength=1.8)
    fig.savefig(f'var_{v0}.png', dpi=170); fig.savefig(f'var_{v0}.pdf')

if v == 'D':   # (i) and (ii) overlaid: one L_adv panel with all line-search runs
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), constrained_layout=True)
    allLS = ['a', 'b', 'c1', 'c75', 'd', 'dp', 'e', 'f', 'w4', 'w2']
    draw(ax[0], allLS, 'gA'); ax[0].set_title('(i) ' + GA); ax[0].set_ylim(1e-26, 1e2); ax[0].set_yticks([1e-24, 1e-16, 1e-8, 1e0])
    draw(ax[1], ['c1', 'w4', 'w2', 'nols'], 'gN', log=False); ax[1].axhline(0.0116, color='#bdbdbd', lw=0.7, ls=':'); ax[1].set_ylim(0, 0.032); ax[1].set_title('(ii) ' + GN)
    ax[1].annotate(r'$\|\nabla\mathcal{L}_N(\mathbf{c})\|^2$', (3e4, 0.0116), xytext=(0, 3), textcoords='offset points', fontsize=6, color='#666666', ha='center')
    draw(ax[2], allLS, 'nu', log=False); ax[2].set_ylim(0, 0.35); ax[2].set_title(r'(iii) $\hat{\nu}_k$')
    h, l = [], []
    for a_ in ax:
        hh, ll = a_.get_legend_handles_labels()
        for x, y_ in zip(hh, ll):
            if y_ not in l: h.append(x); l.append(y_)
    fig.legend(h, l, loc='outside lower center', ncol=6, frameon=False, handlelength=1.8)
    fig.savefig('var_D.png', dpi=170); fig.savefig('var_D.pdf')

if v == 'S':   # fig:toy-shares in the style of variant D (same colors, widths, order)
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.3), constrained_layout=True)
    SRC = {'a': (E['zero'], 0), 'b': (E['geo'], 0), 'c1': (L, Q.index(1.0)), 'c75': (L, Q.index(0.75)), 'd': (L, Q.index(0.5)), 'dp': (L, Q.index(0.25)),
           'e': (L, Q.index(0.0)), 'f': (E['prev'], 0), 'w4': (E['winc'], 0), 'w2': (E['winc2'], 0)}
    for kk, (D, i) in SRC.items():
        name, col, ls = S[kk][:3]; k = np.array(D['k'])
        A = np.array(D['A'], float)[:, i]; Ap = np.array(D['Ap'], float)[:, i]; Bp = np.array(D['Bp'], float)[:, i]; Bm = np.array(D['Bm'], float)[:, i]
        kw = dict(color=col, ls=ls, lw=0.5, zorder=1 if kk == 'f' else 2, label=name)
        ax[0].semilogx(k, Ap, **kw); Am = A - Ap; ax[1].loglog(k, np.where(Am > 0, Am, np.nan), marker='.', ms=1.8, **kw); ax[2].semilogx(k, Bp, **kw); ax[3].semilogx(k, Bm, **kw)   # (ii): isolated nonzero shares of A_- drawn as dots
    for a_, t in zip(ax, [r'(i) $\mathcal{A}_+$', r'(ii) $\mathcal{A}_-$', r'(iii) $\mathcal{B}_+$', r'(iv) $\mathcal{B}_-$']):
        a_.set_title(t); a_.grid(color='#e6e6e6', lw=0.5); a_.set_xlabel('iteration $k$'); a_.set_xlim(1, max(L['k']))
    for a_ in (ax[0], ax[2], ax[3]): a_.set_ylim(0, 1)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=5, frameon=False, handlelength=1.8)
    fig.savefig('var_S.png', dpi=170); fig.savefig('var_S.pdf')
