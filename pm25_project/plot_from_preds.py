# -*- coding: utf-8 -*-
"""plot_from_preds.py — results_preds/preds/*.npz'den F3 (güvenilirlik), PIT, F7 (cost–loss); F4 (kış epizodu) henüz yok.
Kullanım: python plot_from_preds.py results_preds figures"""
import sys, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = sys.argv[1] if len(sys.argv) > 1 else "results_preds"; out = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(out, exist_ok=True)
H = 1  # grafikler için ufuk indeksi (0=8sa, 1=24sa, 2=72sa)
def load(p):
    d = np.load(p); return {k: d[k] for k in d.files}
def prob_exceed(d, tau, j):
    if "pred_samples" in d: return (d["pred_samples"][:, j, :] > tau).mean(-1)
    q, lv = d["pred_quantiles"][:, j, :], np.asarray([0.05, 0.25, 0.5, 0.75, 0.95])
    lv = d["pred_levels"] if "pred_levels" in d else lv
    # kuantillerden P(y>tau): doğrusal enterpolasyonla CDF
    return np.array([1 - np.interp(tau, qq, lv, left=0.0, right=1.0) for qq in q])
files = sorted(glob.glob(os.path.join(src, "preds", "lstm_corr_*_s0.npz")))
names = [os.path.basename(f)[:-4].replace("lstm_corr_", "").replace("_s0", "") for f in files]
D = [load(f) for f in files]
if not D: raise SystemExit("npz bulunamadı")
taus = D[0]["taus"]; tau = float(taus[np.argmin(np.abs(taus - 75))])
# F3 güvenilirlik diyagramı
fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.plot([0, 1], [0, 1], "k--", lw=1)
for n, d in zip(names, D):
    p = prob_exceed(d, tau, H); e = (d["y_true"][:, H] > tau)
    b = np.clip((p * 10).astype(int), 0, 9)
    xs = [p[b == k].mean() for k in range(10) if (b == k).sum() > 20]; ys = [e[b == k].mean() for k in range(10) if (b == k).sum() > 20]
    ax.plot(xs, ys, "o-", label=n, ms=3)
ax.set_xlabel("Tahmin edilen aşım olasılığı"); ax.set_ylabel("Gözlenen aşım sıklığı"); ax.set_title(f"Güvenilirlik (τ={tau:g}, 24 sa)"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(out, "F3_guvenilirlik.png"), dpi=200)
# PIT (yalnız örneklem tabanlı yöntemler)
fig, axs = plt.subplots(1, 2, figsize=(8, 3))
for ax, (n, d) in zip(axs, [(n, d) for n, d in zip(names, D) if "pred_samples" in d]):
    pit = (d["pred_samples"][:, H, :] < d["y_true"][:, H, None]).mean(-1); ax.hist(pit, bins=10, density=True); ax.axhline(1, color="k", ls="--"); ax.set_title(f"PIT: {n}")
fig.tight_layout(); fig.savefig(os.path.join(out, "PIT_histogram.png"), dpi=200)
# F7 cost–loss (değer skoru, eşik τ, ensemble olmayan ilk yöntem de dahil)
fig, ax = plt.subplots(figsize=(5, 4)); r = np.linspace(0.02, 0.98, 49)
for n, d in zip(names, D):
    p = prob_exceed(d, tau, H); e = (d["y_true"][:, H] > tau); s = e.mean()
    V = []
    for a in r:                       # a = C/L (koruma maliyeti / kayıp), L=1
        warn = p >= a
        e_f = a * warn.mean() + (e & ~warn).mean()      # tahmine göre beklenen gider
        e_clim = min(a, s)                               # iklimsel en iyi sabit strateji
        e_perf = a * s                                   # mükemmel tahmin
        V.append((e_clim - e_f) / (e_clim - e_perf + 1e-12))
    ax.plot(r, V, label=n)
ax.set_xlabel("Maliyet/kayıp oranı"); ax.set_ylabel("Değer skoru"); ax.set_ylim(-0.2, 1); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(out, "F7_cost_loss.png"), dpi=200)
print("yazıldı:", out)
