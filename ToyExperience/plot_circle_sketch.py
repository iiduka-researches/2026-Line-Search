"""2026-11-29 (Claude): conflict version: c = (1.05, 0) off the circle (as grid_conf.py with CX = 1.05).
2026-11-29 (Claude): small illustration of the problem of Section sec:exp-toy (setting of grid_gauss.py: sigma = 0.1, x0 = (-0.6, 0.8), c = (1.05, 0)).
Unit circle = minimizers of L_N; star = c (minimizer of L_adv); one sample path with the line search (eta_k = beta/j) and one without it (alpha_k = beta/j).
Colors from the dataviz reference palette (slot 1 blue for the line-search path, gray for the control)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7.5, 'legend.fontsize': 6.5, 'pdf.fonttype': 42, 'axes.edgecolor': '#999999', 'axes.linewidth': 0.6,
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
c = np.array([1.05, 0.0]); x0 = np.array([-0.6, 0.8]); SIG, abar, beta, cA = 0.1, 0.5, 0.5, 1e-4
def path(ls, K=3000, seed=3):
    rng = np.random.default_rng(seed); x = x0.copy(); P = [x.copy()]
    for k in range(K):
        j = k + 1; d = -(((x @ x) - 1)*x + SIG*rng.standard_normal(2)); g = x - c; sl = g @ d; a_k = beta/j
        if ls and sl < 0:
            a = abar
            for _ in range(30):
                if 0.5*np.sum((x + a*d - c)**2) <= 0.5*(g @ g) + cA*a*sl: a_k = a; break
                a *= 0.5
        x = x + a_k*d; P.append(x.copy())
    return np.array(P)
fig, ax = plt.subplots(figsize=(2.0, 1.75), constrained_layout=True)
g1, g2 = np.meshgrid(np.linspace(-1.6, 2.6, 260), np.linspace(-1.4, 2.2, 220))
ax.contour(g1, g2, 0.5*((g1 - c[0])**2 + g2**2), levels=[0.1, 0.4, 0.9, 1.6, 2.5, 3.6], colors='#e0e0e0', linewidths=0.6)
t = np.linspace(0, 2*np.pi, 400); ax.plot(np.cos(t), np.sin(t), color='#191919', lw=1.2, label=r'$\arg\min\, \mathcal{L}_N$')
Pn = path(False, seed=0); Pl = path(True, seed=0)   # one run, seed 0 (the first seed; not selected)
ax.plot(Pn[:, 0], Pn[:, 1], color='#ec4647', lw=1.1, alpha=1.0, zorder=4, label='without line search')
ax.plot(Pl[:, 0], Pl[:, 1], color='#257de0', lw=0.7, alpha=0.9, label='with line search')
ax.plot(*x0, 'o', ms=5, mfc='white', mec='#191919', mew=1.0, zorder=5)
ax.annotate(r'$\mathbf{x}_0$', x0, xytext=(-7, -2), textcoords='offset points', fontsize=6.5, color='#191919', ha='right', va='center')
ax.plot(*c, '*', ms=10, color='#191919', zorder=5)
ax.annotate(r'$\mathbf{c} = \arg\min\, \mathcal{L}_{\mathrm{adv}}$', c, xytext=(8, 0), textcoords='offset points', fontsize=6, color='#191919', ha='left', va='center')
ax.set_xlim(-1.6, 2.6); ax.set_ylim(-1.4, 2.2); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]

ax.legend(loc='upper right', fontsize=5, frameon=True, framealpha=0.92, facecolor='white', edgecolor='none', handlelength=1.3, borderpad=0.3, labelspacing=0.25, handletextpad=0.4)
fig.savefig('fig_circle_sketch.pdf'); fig.savefig('fig_circle_sketch.png', dpi=200)
print('no-LS max dist from x0', np.sqrt(((Pn - x0)**2).sum(1)).max(), 'LS end', Pl[-1], 'dist to c', np.linalg.norm(Pl[-1] - c))
