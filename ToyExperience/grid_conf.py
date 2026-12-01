"""Circle experiment restored from an archived script.
The manuscript defaults are sigma=0.1, c=(1.05,0), with a
step-size cap 0.2 for window conditions and 0.5 otherwise.
Usage: python grid_conf.py CONDITION RUNS ITERATIONS OUTPUT.json
Conditions: ls, nols, zero, geo, prev, winc. Override SIG, CX, ABAR, AMIN.
"""
import numpy as np, sys, json
cond, P, K, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; import os; SIG = float(os.environ.get('SIG', '0.1'))   # noise level (2026-11-29: env SIG)
Q = np.array([1.0]) if cond == 'winc' else np.array([0.0]) if cond in ('zero', 'geo', 'prev') else np.array([0, 0.25, 0.5, 0.75, 1.0]); abar, cA, beta, sig = 0.5, 1e-4, 0.5, 0.5
import os; CX = float(os.environ.get('CX', '1.05')); c = np.array([CX, 0.0]);   # CX > 1: conflict (c off the circle)
abar = float(os.environ.get('ABAR', '0.2' if cond == 'winc' or os.environ.get('WIN') == '1' else '0.5'))
LS = cond not in ('nols', 'nolsq'); amin = float(os.environ.get('AMIN', '1e-4' if (cond == 'winc' or os.environ.get('WIN') == '1') else '0.0'))   # bounded window lower endpoint; AMIN allows controlled sweeps
U = sig*np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float); rng = np.random.default_rng({'ls': 1, 'win': 2, 'nols': 3, 'out': 4, 'zero': 5, 'geo': 6, 'prev': 7, 'winc': 8}[cond])
X = np.tile(np.array([-0.6, 0.8]), (len(Q), P, 1)); OMEGA = 0.99; APREV = np.full((len(Q), P), beta); XMAX = np.zeros(len(Q))
edges = np.unique(np.round(np.logspace(0, np.log10(K), 60)).astype(int)); e_i = 0
rec = {kk: [] for kk in ['k', 'gA', 'gN', 'ang', 'nu', 'A', 'Bp', 'Bm', 'Ap']}; S = np.zeros((6, len(Q))); n = 0
TOT = np.zeros((3, len(Q))); TOTAP = np.zeros(len(Q)); RR = 0.01
for k in range(K):
    j = k + 1
    if cond == 'zero': eta = np.zeros((len(Q), P))                       # Cor. rates (a): eta_k = 0
    elif cond == 'geo': eta = np.full((len(Q), P), beta*OMEGA**j)        # (b): eta_k = beta omega^j
    elif cond == 'prev': eta = APREV.copy()                              # (f): eta_k = alpha_{k-1}, eta_0 = beta <= abar
    else: eta = np.broadcast_to((beta/j**Q)[:, None], (len(Q), P))
    if amin > 0 and cond != 'zero': eta = np.clip(eta, amin, abar)   # (a) keeps eta_k = 0; beta*omega^j underflows to 0 near j = 74000, so clip by case, not by value   # window: the fallback step-size is at least amin
    G = ((X**2).sum(-1, keepdims=True) - 1)*X
    d = -(G + SIG*rng.standard_normal((len(Q), P, 2))); g = X - c; sl = (g*d).sum(-1); g2 = (g**2).sum(-1)
    alpha = np.array(eta, float).copy(); acc = np.zeros((len(Q), P), bool); desc = sl < 0
    if LS:
        a = np.where(desc, abar, 0.0); done = ~desc
        for _ in range(30):
            if done.all(): break
            ok = (~done) & (a >= amin) & (0.5*((X + a[..., None]*d - c)**2).sum(-1) <= 0.5*g2 + cA*a*sl)
            alpha = np.where(ok, a, alpha); acc |= ok; done |= ok; a = a*0.5
    nd2 = (d**2).sum(-1); cos2 = np.where((nd2 > 0) & (g2 > 0), sl**2/np.maximum(nd2*g2, 1e-300), 0.0)
    Ap = acc & (nd2 >= (RR**2)*g2)   # A_+: returned step-size and |d_k| >= r |grad L_adv(x_k)| (Prop. decrease (iii) then gives the decrease inequality)
    fr = np.array([acc.mean(1), (desc & ~acc).mean(1), (~desc).mean(1)]) if LS else np.array([np.zeros(len(Q)), desc.mean(1), (~desc).mean(1)])
    S += np.vstack([fr, (cos2*Ap*g2).mean(1), g2.mean(1), Ap.mean(1)]); n += 1; TOT += fr; TOTAP += Ap.mean(1)
    X = X + alpha[..., None]*d; APREV = alpha.copy(); XMAX = np.maximum(XMAX, np.sqrt((X**2).sum(-1)).max(1))
    if j == edges[e_i]:
        r2 = (X**2).sum(-1); GN = (r2[..., None] - 1)*X
        rec['k'].append(j); rec['gA'].append(((X - c)**2).sum(-1).mean(1).tolist()); rec['gN'].append((GN**2).sum(-1).mean(1).tolist())
        rec['ang'].append(np.abs(np.arctan2(X[..., 1], X[..., 0])).mean(1).tolist())
        rec['nu'].append((S[3]/np.maximum(S[4], 1e-300)).tolist())
        for t, kk in enumerate(['A', 'Bp', 'Bm']): rec[kk].append((S[t]/n).tolist())
        rec['Ap'].append((S[5]/n).tolist())   # share of A_+ in the window
        S[:] = 0; n = 0; e_i += 1
json.dump(dict(sigma=SIG, cx=CX, abar=abar, amin=amin, beta=beta, omega=OMEGA, cond=cond, Q=Q.tolist(), P=P, K=K, share_total=(TOT/K).tolist(), share_Aplus=(TOTAP/K).tolist(), r=RR, xmax=XMAX.tolist(), **rec), open(OUT, 'w')); print('done', cond)
