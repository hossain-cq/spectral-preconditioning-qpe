"""
step5_noise_fidelity_analysis.py

Noise fidelity analysis for spectral preconditioning paper.

Model:
  Under a depolarizing noise model with error rate epsilon per
  two-qubit gate, the circuit output fidelity decays as:
    F(D, epsilon) = (1 - epsilon)^{CX_count}
  where CX_count is the number of two-qubit gates.

  For the corrected QPE circuit:
    CX_count(m) = m*(m+1)   [O(m^2) from QFT dominance]

  Key questions answered:
  1. What output fidelity does raw vs filtered QPE achieve
     for a given hardware error rate epsilon?
  2. What minimum gate fidelity (1-epsilon) is needed to
     achieve F > F_target = 0.9 for each system?
  3. How does the noise advantage grow with bond length
     (molecular systems)?
  4. What is the fidelity crossover: at what epsilon does
     filtered QPE become meaningfully better?
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'axes.labelsize': 12, 'axes.titlesize': 11,
    'figure.dpi': 150, 'pdf.fonttype': 42,
    'savefig.dpi': 300, 'lines.linewidth': 2.0,
    'lines.markersize': 6,
})

# ─────────────────────────────────────────────────────────────
# Noise model
# ─────────────────────────────────────────────────────────────

def cx_count(m):
    """
    CX gate count for corrected QPE circuit with m precision qubits.
    O(m^2) from QFT + O(m) from controlled phase kicks.
    Fitted from empirical data: CX ≈ m*(m+1)
    """
    return int(m * (m + 1))

def circuit_fidelity(m, epsilon):
    """
    Output fidelity under depolarizing noise.
    F = (1 - epsilon)^{CX_count(m)}
    
    This is a lower bound: it counts only two-qubit gate errors,
    which dominate on superconducting hardware where
    epsilon_CX ~ 10x epsilon_single.
    """
    n_cx = cx_count(m)
    return (1.0 - epsilon) ** n_cx

def min_fidelity_gate(m, F_target=0.90):
    """
    Minimum gate fidelity (1 - epsilon) needed to achieve
    output fidelity F >= F_target with m precision qubits.
    Solves: (1 - epsilon)^{CX(m)} = F_target
    → epsilon* = 1 - F_target^{1/CX(m)}
    → gate_fidelity* = F_target^{1/CX(m)}
    """
    n_cx = cx_count(m)
    if n_cx == 0:
        return 1.0
    return F_target ** (1.0 / n_cx)

def fidelity_gain(m_raw, m_filt, epsilon):
    """
    Fidelity gain from spectral preconditioning:
    ΔF = F(m_filt, epsilon) - F(m_raw, epsilon)
    """
    return (circuit_fidelity(m_filt, epsilon) -
            circuit_fidelity(m_raw,  epsilon))

def crossover_epsilon(m_raw, m_filt, F_target=0.90):
    """
    Error rate epsilon at which filtered QPE first achieves
    F_target while raw QPE cannot.
    i.e., epsilon where F(m_filt, epsilon) = F_target.
    """
    if m_filt == 0:
        return 1.0  # trivial circuit, always succeeds
    def f(eps):
        return circuit_fidelity(m_filt, eps) - F_target
    try:
        return brentq(f, 1e-6, 0.999)
    except ValueError:
        return np.nan

# ─────────────────────────────────────────────────────────────
# System data from corrected hardware pipeline
# ─────────────────────────────────────────────────────────────

SYSTEMS = {
    'LiH': {
        'm_raw': 6, 'm_filt': 2,
        'Delta_m': 5.12, 'alpha': 0.271,
        'color': '#1f77b4', 'marker': 'o',
    },
    'Breast Cancer': {
        'm_raw': 3, 'm_filt': 1,
        'Delta_m': 2.33, 'alpha': 0.422,
        'color': '#d62728', 'marker': 's',
    },
    'Digits': {
        'm_raw': 4, 'm_filt': 2,
        'Delta_m': 3.45, 'alpha': 0.380,
        'color': '#2ca02c', 'marker': '^',
    },
    'Stress Test': {
        'm_raw': 11, 'm_filt': 6,
        'Delta_m': 5.64, 'alpha': 0.114,
        'color': '#9467bd', 'marker': 'D',
    },
}

# Realistic hardware error rates (current superconducting devices)
# IBM Eagle: ~0.5-1% per CX gate
# Google Sycamore: ~0.5% per CX gate  
# Near-term target: ~0.1%
EPSILON_RANGE = np.logspace(-4, -1, 500)  # 0.01% to 10%

F_TARGET = 0.90   # 90% output fidelity target

# ─────────────────────────────────────────────────────────────
# Figure 1: Fidelity vs error rate — all systems (2x2)
# ─────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
axes = axes.flatten()
panels = ['(a)', '(b)', '(c)', '(d)']

noise_results = []

for i, (name, data) in enumerate(SYSTEMS.items()):
    ax   = axes[i]
    m_r  = data['m_raw']
    m_f  = data['m_filt']
    col  = data['color']

    F_raw  = [circuit_fidelity(m_r, eps) for eps in EPSILON_RANGE]
    F_filt = [circuit_fidelity(m_f, eps) for eps in EPSILON_RANGE]

    ax.semilogx(EPSILON_RANGE, F_raw,
                color=col, linestyle='--', linewidth=2.2,
                label=f'Raw QPE ($m={m_r}$)')
    ax.semilogx(EPSILON_RANGE, F_filt,
                color=col, linestyle='-',  linewidth=2.2,
                label=f'Filtered QPE ($m_f={m_f}$)')

    # F_target line
    ax.axhline(F_TARGET, color='black', linestyle=':',
               linewidth=1.2, label=f'F_target={F_TARGET}')

    # Current hardware range
    ax.axvspan(0.005, 0.01, alpha=0.10, color='orange',
               label='Current hardware (0.5–1%)')

    # Near-term target
    ax.axvspan(0.001, 0.002, alpha=0.12, color='green',
               label='Near-term target (0.1–0.2%)')

    # Minimum gate fidelity lines
    eps_raw  = 1.0 - min_fidelity_gate(m_r,  F_TARGET)
    eps_filt = 1.0 - min_fidelity_gate(m_f,  F_TARGET)

    if not np.isnan(eps_raw):
        ax.axvline(eps_raw,  color=col, linestyle='-.', linewidth=1.2,
                   alpha=0.7)
    if not np.isnan(eps_filt):
        ax.axvline(eps_filt, color=col, linestyle='-',  linewidth=1.2,
                   alpha=0.7)

    ax.set_xlabel(r'Gate error rate $\varepsilon$')
    ax.set_ylabel('Output fidelity $F$')
    ax.set_title(f'{panels[i]} {name}')
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(EPSILON_RANGE[0], EPSILON_RANGE[-1])
    ax.legend(fontsize=8, frameon=True, loc='lower left')
    ax.grid(alpha=0.3, which='both')
    ax.text(-0.15, 1.06, panels[i], transform=ax.transAxes,
            fontsize=12, fontweight='bold')

    # Store results
    noise_results.append({
        'system':        name,
        'm_raw':         m_r,
        'm_filt':        m_f,
        'CX_raw':        cx_count(m_r),
        'CX_filt':       cx_count(m_f),
        'eps_star_raw':  eps_raw,
        'eps_star_filt': eps_filt,
        'gate_fid_raw':  min_fidelity_gate(m_r,  F_TARGET),
        'gate_fid_filt': min_fidelity_gate(m_f,  F_TARGET),
        'F_raw_1pct':    circuit_fidelity(m_r,  0.01),
        'F_filt_1pct':   circuit_fidelity(m_f,  0.01),
        'F_raw_01pct':   circuit_fidelity(m_r,  0.001),
        'F_filt_01pct':  circuit_fidelity(m_f,  0.001),
    })

fig.suptitle('Noise Fidelity Analysis: Raw vs Spectrally Preconditioned QPE\n'
             'Depolarizing noise model, F=(1-eps)^CX',
             fontsize=12, fontweight='bold')
fig.tight_layout()
fig.savefig('step5_fidelity_vs_epsilon.pdf',
            bbox_inches='tight')
fig.savefig('step5_fidelity_vs_epsilon.png',
            bbox_inches='tight', dpi=200)
plt.close(fig)
print("Figure 1 saved: fidelity vs epsilon")

# ─────────────────────────────────────────────────────────────
# Figure 2: Minimum gate fidelity required (bar chart)
# ─────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

names  = list(SYSTEMS.keys())
colors = [SYSTEMS[n]['color'] for n in names]

x      = np.arange(len(names))
width  = 0.35

gf_raw  = [noise_results[i]['gate_fid_raw']  for i in range(len(names))]
gf_filt = [noise_results[i]['gate_fid_filt'] for i in range(len(names))]

ax = axes[0]
bars1 = ax.bar(x - width/2, gf_raw,  width, label='Raw QPE',
               color=[c + '88' for c in colors],
               edgecolor=colors, linewidth=1.5)
bars2 = ax.bar(x + width/2, gf_filt, width, label='Filtered QPE',
               color=colors, edgecolor=colors, linewidth=1.5,
               alpha=0.9)

# Current hardware line
ax.axhline(0.995, color='orange', linestyle='--', linewidth=1.5,
           label='Current hardware (99.5%)')
ax.axhline(0.999, color='green',  linestyle='--', linewidth=1.5,
           label='Near-term target (99.9%)')

ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
ax.set_ylabel(f'Min. gate fidelity for $F>{F_TARGET}$')
ax.set_title(f'(a) Required Gate Fidelity\nto Achieve $F={F_TARGET}$ Output')
ax.set_ylim(0.90, 1.001)
ax.legend(fontsize=8.5, frameon=True)
ax.grid(alpha=0.3, axis='y')

# Add value labels on bars
for bar in bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., h + 0.0003,
            f'{h:.4f}', ha='center', va='bottom', fontsize=7.5,
            fontweight='bold')

# Panel (b): Fidelity at fixed epsilon values
ax2 = axes[1]

epsilons_fixed = [0.001, 0.005, 0.01]  # 0.1%, 0.5%, 1%
ep_labels      = ['0.1%', '0.5%', '1.0%']
ep_colors      = ['#2ca02c', '#ff7f0e', '#d62728']

x2 = np.arange(len(names))
n_eps = len(epsilons_fixed)
w2    = 0.20
offsets = np.linspace(-(n_eps-1)*w2/2, (n_eps-1)*w2/2, n_eps)

for j, (eps, ep_lab, ep_col) in enumerate(
        zip(epsilons_fixed, ep_labels, ep_colors)):

    F_raws  = [circuit_fidelity(SYSTEMS[n]['m_raw'],  eps) for n in names]
    F_filts = [circuit_fidelity(SYSTEMS[n]['m_filt'], eps) for n in names]

    ax2.bar(x2 + offsets[j] - w2/4, F_raws,  w2/2,
            color=ep_col, alpha=0.35, edgecolor=ep_col,
            linewidth=0.8)
    ax2.bar(x2 + offsets[j] + w2/4, F_filts, w2/2,
            color=ep_col, alpha=0.85, edgecolor=ep_col,
            linewidth=0.8, label=f'eps={ep_lab}')

ax2.axhline(F_TARGET, color='black', linestyle=':',
            linewidth=1.5, label=f'F_target={F_TARGET}')

ax2.set_xticks(x2)
ax2.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
ax2.set_ylabel('Output fidelity $F$')
ax2.set_title('(b) Output Fidelity at Fixed Error Rates\n'
              'Faded = raw QPE, solid = filtered QPE')
ax2.set_ylim(0, 1.05)
ax2.legend(fontsize=8.5, frameon=True, loc='upper right')
ax2.grid(alpha=0.3, axis='y')

fig.tight_layout()
fig.savefig('step5_gate_fidelity_required.pdf',
            bbox_inches='tight')
fig.savefig('step5_gate_fidelity_required.png',
            bbox_inches='tight', dpi=200)
plt.close(fig)
print("Figure 2 saved: gate fidelity required")

# ─────────────────────────────────────────────────────────────
# Figure 3: Bond-stretch noise analysis (LiH + BeH2)
# ─────────────────────────────────────────────────────────────

df_lih  = pd.read_csv('step4_lih_bond_stretch.csv')
df_beh2 = pd.read_csv('step4_beh2_bond_stretch.csv')

fig, axes = plt.subplots(2, 3, figsize=(14, 9))

epsilon_fixed = [0.001, 0.005, 0.01]  # 0.1%, 0.5%, 1%
ep_styles     = ['-', '--', '-.']
ep_colors_mol = ['#2ca02c', '#ff7f0e', '#d62728']

for row_idx, (df_mol, mol_name, mol_label) in enumerate([
    (df_lih,  'lih',  'LiH'),
    (df_beh2, 'beh2', 'BeH$_2$'),
]):
    df_w = df_mol[df_mol['width'] == 0.005].copy()

    # (col 0): m_raw and m_f vs bond length
    ax = axes[row_idx, 0]
    ax.plot(df_w['bond_length'], df_w['m_raw'],
            'k-o', markersize=4, linewidth=2, label='$m$ (raw)')
    ax.plot(df_w['bond_length'], df_w['m_filtered'],
            's--', color='#1f77b4', markersize=4,
            linewidth=2, label='$m_f$ (filtered)')
    ax.fill_between(df_w['bond_length'],
                    df_w['m_filtered'], df_w['m_raw'],
                    alpha=0.15, color='#1f77b4')
    ax.set_xlabel('Bond length (Å)')
    ax.set_ylabel('Precision qubits')
    ax.set_title(f'{mol_label}: Precision qubit savings')
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)

    # (col 1): Output fidelity vs bond length at fixed epsilon
    ax = axes[row_idx, 1]
    for eps, ls, ec in zip(epsilon_fixed, ep_styles, ep_colors_mol):
        F_raw  = [circuit_fidelity(int(m), eps)
                  for m in df_w['m_raw']]
        F_filt = [circuit_fidelity(int(m), eps)
                  for m in df_w['m_filtered']]
        ax.plot(df_w['bond_length'], F_raw,
                linestyle=ls, color=ec, linewidth=1.5, alpha=0.5)
        ax.plot(df_w['bond_length'], F_filt,
                linestyle=ls, color=ec, linewidth=2.0,
                label=f'eps={eps*100:.1f}pct')

    ax.axhline(F_TARGET, color='black', linestyle=':',
               linewidth=1.2, label='F_target=0.9')
    ax.set_xlabel('Bond length (Å)')
    ax.set_ylabel('Output fidelity $F$')
    ax.set_title(f'{mol_label}: Fidelity vs bond length\n'
                 'Faded=raw, solid=filtered')
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    # (col 2): Min gate fidelity needed vs bond length
    ax = axes[row_idx, 2]
    gf_raw  = [min_fidelity_gate(int(m), F_TARGET)
               for m in df_w['m_raw']]
    gf_filt = [min_fidelity_gate(int(m), F_TARGET)
               for m in df_w['m_filtered']]

    ax.plot(df_w['bond_length'], gf_raw,
            'k-o', markersize=4, linewidth=2,
            label='Raw QPE requirement')
    ax.plot(df_w['bond_length'], gf_filt,
            's--', color='#1f77b4', markersize=4,
            linewidth=2, label='Filtered QPE requirement')
    ax.fill_between(df_w['bond_length'], gf_filt, gf_raw,
                    alpha=0.15, color='#1f77b4',
                    label='Relaxed requirement')

    # Hardware benchmarks
    ax.axhline(0.995, color='orange', linestyle='--',
               linewidth=1.2, label='Current HW (99.5%)')
    ax.axhline(0.999, color='green',  linestyle='--',
               linewidth=1.2, label='Near-term (99.9%)')

    ax.set_xlabel('Bond length (Å)')
    ax.set_ylabel(f'Min. gate fidelity for $F>{F_TARGET}$')
    ax.set_title(f'{mol_label}: Gate fidelity requirement')
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.3)
    ax.set_ylim(0.94, 1.001)

# Panel labels
panel_labels = ['(a)','(b)','(c)','(d)','(e)','(f)']
for i, ax in enumerate(axes.flatten()):
    ax.text(-0.15, 1.06, panel_labels[i],
            transform=ax.transAxes,
            fontsize=12, fontweight='bold')

fig.suptitle('Noise Fidelity Analysis: Bond-Stretch Molecular Systems\n'
             'LiH and BeH2 (FCI/STO-3G, w=0.005)',
             fontsize=12, fontweight='bold', y=1.01)
fig.tight_layout()
fig.savefig('step5_bond_stretch_noise.pdf',
            bbox_inches='tight')
fig.savefig('step5_bond_stretch_noise.png',
            bbox_inches='tight', dpi=200)
plt.close(fig)
print("Figure 3 saved: bond-stretch noise analysis")

# ─────────────────────────────────────────────────────────────
# Print summary table for LaTeX
# ─────────────────────────────────────────────────────────────

print("\n" + "="*75)
print("NOISE FIDELITY SUMMARY TABLE")
print("="*75)
print(f"{'System':<16} {'m_raw':<7} {'m_f':<6} {'CX_raw':<9} "
      f"{'CX_f':<8} {'GF_raw':<10} {'GF_filt':<10} "
      f"{'F@1%_raw':<10} {'F@1%_filt'}")
print("-"*75)

for r in noise_results:
    print(f"{r['system']:<16} {r['m_raw']:<7} {r['m_filt']:<6} "
          f"{r['CX_raw']:<9} {r['CX_filt']:<8} "
          f"{r['gate_fid_raw']:.5f}   "
          f"{r['gate_fid_filt']:.5f}   "
          f"{r['F_raw_1pct']:.4f}     "
          f"{r['F_filt_1pct']:.4f}")

print("\n")
print(f"{'System':<16} {'F@0.1%_raw':<14} {'F@0.1%_filt':<14} "
      f"{'Fidelity gain @0.1%'}")
print("-"*60)
for r in noise_results:
    gain = r['F_filt_01pct'] - r['F_raw_01pct']
    print(f"{r['system']:<16} {r['F_raw_01pct']:.6f}       "
          f"{r['F_filt_01pct']:.6f}       "
          f"+{gain:.6f}")

# Save results CSV
pd.DataFrame(noise_results).to_csv(
    'step5_noise_results.csv', index=False)
print("\nAll results saved.")
