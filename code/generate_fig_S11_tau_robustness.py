#!/usr/bin/env python3
"""
generate_fig_S11_tau_robustness.py
====================================
Generates Fig S11 (prop3_tau_robustness.pdf) for the Supplementary
Information — numerical verification of Proposition 3 (tau placement
robustness).

No PySCF or Qiskit required.  Only numpy + matplotlib.

Usage
-----
    pip install numpy matplotlib
    python3 generate_fig_S11_tau_robustness.py

Output
------
    prop3_tau_robustness.pdf   (place in same folder as npj_SI.tex)

Scientific content
------------------
Proposition 3 (main text) states that the gap amplification
    Delta_f(eps) = sigma((Delta_lam/2 - eps)/w) - sigma((-Delta_lam/2 - eps)/w)
requires accuracy |eps| = O(w) in tau, not O(Delta_lam).
In the near-degenerate regime (w >> Delta_lam) the method is most
robust precisely where it is most needed.

Panel (a) — Universal robustness curve:  Delta_f(eps)/Delta_f(0)  vs |eps|/w
            for five w/Delta_lam ratios covering the full range of our systems.
Panel (b) — LiH at R=5.0 A (w/Delta_lam = 0.22):
            Delta_m vs |eps|; CASSCF(2,2) and HF/MP2 markers.
Panel (c) — BeH2 at equilibrium (w/Delta_lam = 10.0):
            Delta_m vs |eps|; classical methods fail, two-stage QPE annotation.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Global style (match rest of paper) ────────────────────────
plt.rcParams.update({
    'font.family':     'serif',
    'font.size':       11,
    'axes.labelsize':  12,
    'axes.titlesize':  11,
    'legend.fontsize': 8.5,
    'savefig.dpi':     200,
    'pdf.fonttype':    42,
    'lines.linewidth': 2.0,
    'lines.markersize': 6,
})

# ── Core functions ─────────────────────────────────────────────
def sigmoid(x):
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))

def delta_f(dl, eps, w):
    """
    Amplified gap when tau is displaced by eps from the true midpoint.
    dl  : original gap Delta_lambda
    eps : tau displacement (eps=0 -> exact midpoint)
    w   : filter width
    """
    return sigmoid((dl/2.0 - eps) / w) - sigmoid((-dl/2.0 - eps) / w)

def bit_saving(dl, df):
    """Integer bit saving Delta_m = m_raw - m_filtered."""
    if df <= 1e-15:
        return 0
    m_raw  = int(np.ceil(np.log2(1.0 / max(dl,  1e-15))))
    m_filt = int(np.ceil(np.log2(1.0 / max(df,  1e-15))))
    return max(0, m_raw - m_filt)

def eps_at_first_drop(dl, w, n=200_000):
    """
    Find smallest |eps| where Delta_m drops below its value at eps=0.
    Returns eps_crit (in same units as dl and w).
    Returns 3*w if it never drops within [0, 3w].
    """
    dm0 = bit_saving(dl, delta_f(dl, 0.0, w))
    for eps in np.linspace(0.0, 3.0 * w, n):
        if bit_saving(dl, delta_f(dl, eps, w)) < dm0:
            return eps
    return 3.0 * w

# ── System parameters ──────────────────────────────────────────
# (dl, w, m_raw, label, color, marker)
SYSTEMS = {
    'lih':   (0.0238,   0.005, 6,  r'LiH ($R=5.0$\,\AA)',  '#1f77b4', 'o'),
    'beh2':  (4.98e-4,  0.005, 11, r'BeH$_2$ (equil.)',     '#d62728', 's'),
    'stress':(5.00e-4,  0.005, 11, 'Stress Test',           '#2ca02c', '^'),
}

# Classical preprocessing results for LiH (from PySCF, see Table S20)
# (method_name, |eps|, Delta_m, works?)
LIH_CLASSICAL = [
    ('HF',          0.0414,  0, False),
    ('MP2',         0.0337,  0, False),
    ('CASSCF(2,2)', 0.0086,  5, True ),
]
LIH_FCI_DM = 5
LIH_W      = 0.005

# ── Build figure ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# ╔══════════════════════════════════════════════════════════════╗
# ║  Panel (a): Universal robustness curve                      ║
# ╚══════════════════════════════════════════════════════════════╝
ax = axes[0]
w_fixed = 0.005

# Five w/Delta_lam ratios covering: large-gap systems, our systems,
# near-degenerate systems
ratios_and_labels = [
    (0.05,  r'$w/\Delta_\lambda=0.05$  (large gap)',     '#e41a1c'),
    (0.22,  r'$w/\Delta_\lambda=0.22$  (LiH $R$=5\AA)', '#ff7f00'),
    (1.0,   r'$w/\Delta_\lambda=1.0$',                   '#4daf4a'),
    (5.0,   r'$w/\Delta_\lambda=5.0$',                   '#377eb8'),
    (10.0,  r'$w/\Delta_\lambda=10.0$ (BeH$_2$)',        '#984ea3'),
]

eps_over_w = np.linspace(0.0, 3.0, 600)
for ratio, lbl, col in ratios_and_labels:
    dl  = w_fixed / ratio          # implied Delta_lam
    df0 = delta_f(dl, 0.0, w_fixed)
    y   = np.array([delta_f(dl, e * w_fixed, w_fixed) for e in eps_over_w])
    y   = np.where(df0 > 1e-15, y / df0, 0.0)
    ax.plot(eps_over_w, y, color=col, lw=2.0, label=lbl)

# Mark the tolerance boundary for each system (dashed vertical)
for nm, (dl, w, _, _, col, _) in SYSTEMS.items():
    eps_c = eps_at_first_drop(dl, w)
    ax.axvline(x=eps_c / w, color=col, ls='--', lw=1.2, alpha=0.75)

ax.axvline(x=1.0, color='black', ls=':', lw=1.8,
           label=r'$|\varepsilon|=w$ boundary')
ax.axhline(y=0.5, color='grey', ls='--', lw=0.8, alpha=0.45)

ax.set_xlabel(r'$|\varepsilon|/w$  (τ displacement in units of $w$)')
ax.set_ylabel(r'$\Delta_f(\varepsilon)/\Delta_f(0)$')
ax.set_title('(a) Universal Robustness Curve', fontweight='bold')
ax.legend(fontsize=7.5, frameon=True, loc='upper right',
          handlelength=1.5, labelspacing=0.4)
ax.set_xlim(0.0, 3.0)
ax.set_ylim(-0.05, 1.08)
ax.grid(alpha=0.3)

# Annotation arrows
ax.annotate('Near-degenerate\n(flat — most robust)',
            xy=(2.6, 0.82), fontsize=7.5, color='#984ea3',
            ha='center',
            bbox=dict(boxstyle='round,pad=0.2', fc='lavender', alpha=0.5))
ax.annotate('Large-gap\n(sensitive, but\nmethod not needed)',
            xy=(0.55, 0.12), fontsize=7.5, color='#e41a1c',
            ha='center',
            bbox=dict(boxstyle='round,pad=0.2', fc='#ffe0e0', alpha=0.5))

# ╔══════════════════════════════════════════════════════════════╗
# ║  Panel (b): LiH  Δm vs |ε|  with classical method markers  ║
# ╚══════════════════════════════════════════════════════════════╝
ax = axes[1]
dl_lih, w_lih = 0.0238, 0.005
eps_max_b = 0.065
eps_arr_b = np.linspace(0.0, eps_max_b, 5000)
dm_arr_b  = np.array([bit_saving(dl_lih, delta_f(dl_lih, e, w_lih))
                       for e in eps_arr_b])

ax.plot(eps_arr_b, dm_arr_b, color='#1f77b4', lw=2.5,
        label=r'LiH ($R=5.0$\,\AA)')

# Safe-zone shading (|eps| < w)
ax.axvspan(0.0, w_lih, alpha=0.10, color='green',
           label=r'Safe zone ($|\varepsilon|<w$)')
ax.axvline(x=w_lih, color='black', ls=':', lw=1.5,
           label=f'$w={w_lih}$')

# Classical method markers
marker_styles = {
    'HF':          dict(color='#d62728', marker='X', s=110, linewidths=0),
    'MP2':         dict(color='#ff7f0e', marker='P', s=100, linewidths=0),
    'CASSCF(2,2)': dict(color='#2ca02c', marker='*', s=160, linewidths=0),
}
for mname, eps_m, dm_m, works in LIH_CLASSICAL:
    style = marker_styles[mname]
    ax.scatter([eps_m], [dm_m], zorder=6,
               label=f'{mname}: $|\\varepsilon|$={eps_m/w_lih:.1f}$w$, '
                     f'$\\Delta m$={dm_m}',
               **style)

# Annotate CASSCF success
ax.annotate(r'CASSCF(2,2)' + '\n' + r'$\Delta m=5$ (matches FCI)',
            xy=(0.0086, 5.0), xytext=(0.015, 4.3),
            fontsize=8, color='#2ca02c',
            arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=1.2))

# Annotate HF/MP2 failure
ax.annotate('HF, MP2 fail\n' + r'($|\varepsilon|\approx7$–$8w$)',
            xy=(0.041, 0.15), xytext=(0.030, 1.8),
            fontsize=8, color='#d62728',
            arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2))

ax.set_xlabel(r'$|\varepsilon|$  (τ displacement)')
ax.set_ylabel(r'Bit saving $\Delta m$')
ax.set_title(r'(b) LiH ($R=5.0$\,\AA): $w/\Delta_\lambda=0.22$',
             fontweight='bold')
ax.legend(fontsize=7.5, frameon=True, loc='upper right',
          handlelength=1.2, labelspacing=0.35)
ax.set_xlim(0.0, eps_max_b)
ax.set_ylim(-0.4, 6.3)
ax.yaxis.set_major_locator(plt.MultipleLocator(1))
ax.grid(alpha=0.3)

# ╔══════════════════════════════════════════════════════════════╗
# ║  Panel (c): BeH2  Δm vs |ε|  with two-stage QPE note       ║
# ╚══════════════════════════════════════════════════════════════╝
ax = axes[2]
dl_beh2, w_beh2 = 4.98e-4, 0.005
eps_max_c = 3.0 * w_beh2        # = 0.015
eps_arr_c = np.linspace(0.0, eps_max_c, 5000)
dm_arr_c  = np.array([bit_saving(dl_beh2, delta_f(dl_beh2, e, w_beh2))
                       for e in eps_arr_c])

ax.plot(eps_arr_c, dm_arr_c, color='#d62728', lw=2.5,
        label=r'BeH$_2$ (equil.)')

# Safe-zone shading
ax.axvspan(0.0, w_beh2, alpha=0.10, color='green',
           label=r'Safe zone ($|\varepsilon|<w$)')
ax.axvline(x=w_beh2, color='black', ls=':', lw=1.5,
           label=f'$w={w_beh2}$')

# All classical methods land at ~10w for BeH2
eps_classical_beh2 = 10.0 * w_beh2   # representative value
dm_classical_beh2  = bit_saving(dl_beh2,
                                delta_f(dl_beh2, eps_classical_beh2, w_beh2))
ax.scatter([eps_classical_beh2], [dm_classical_beh2],
           color='#d62728', marker='X', s=120, zorder=6,
           label=r'All classical (HF/MP2/CASSCF): $|\varepsilon|\approx10w$')

ax.annotate('HF / MP2 / CASSCF\nall fail here\n' +
            r'($|\varepsilon|\approx10w \gg \Delta_\lambda$)',
            xy=(eps_classical_beh2, dm_classical_beh2 + 0.2),
            xytext=(0.007, 3.5),
            fontsize=7.5, color='#d62728',
            arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2))

# Two-stage QPE box
ax.text(0.38, 0.16,
        'Two-stage QPE:\n'
        r'Stage 1: $m_1=8$ bits → locates $\tau$' + '\n'
        r'Stage 2: $m_f=6$ bits (filtered QPE)' + '\n'
        r'Cost: $2^8+2^6=320$ vs $2^{11}=2048$' + '\n'
        r'$\Rightarrow$ $\mathbf{6.4\times}$ saving, no circularity',
        transform=ax.transAxes,
        fontsize=7.8, color='navy', va='bottom',
        bbox=dict(boxstyle='round,pad=0.4',
                  facecolor='#ddeeff', edgecolor='navy', alpha=0.75))

ax.set_xlabel(r'$|\varepsilon|$  (τ displacement)')
ax.set_ylabel(r'Bit saving $\Delta m$')
ax.set_title(r'(c) BeH$_2$ (equil.): $w/\Delta_\lambda=10.0$',
             fontweight='bold')
ax.legend(fontsize=7.5, frameon=True, loc='upper right',
          handlelength=1.2, labelspacing=0.35)
ax.set_xlim(0.0, eps_max_c)
ax.set_ylim(-0.4, 6.3)
ax.yaxis.set_major_locator(plt.MultipleLocator(1))
ax.grid(alpha=0.3)

# ── Overall title and layout ───────────────────────────────────
fig.suptitle(
    r'Proposition 3: $\tau$ Placement Robustness — Numerical Verification',
    fontsize=12, fontweight='bold', y=1.01
)
plt.tight_layout()

# ── Save ───────────────────────────────────────────────────────
outfile = 'prop3_tau_robustness.pdf'
plt.savefig(outfile, dpi=200, bbox_inches='tight')
plt.close('all')
print(f'[OK] {outfile}')
print()
print('Place this PDF in the same folder as npj_SI.tex before compiling.')
