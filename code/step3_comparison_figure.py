"""
step3_comparison_figure.py

Generates a schematic comparison figure showing the three
distinct filtered-QPE approaches:

1. Lee et al. (2025) - filter applied to MEASUREMENT OUTCOMES
   (post-processing / readout filtering)

2. Sakuma et al. (2026) - filter applied to INITIAL STATE
   (state preparation filtering, overlap amplification)

3. Our approach - filter applied to INPUT SPECTRUM
   (spectral preconditioning, precision reduction)

This distinction is the core of Step 3.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.patches import ArrowStyle

plt.rcParams.update({
    'font.family': 'serif',
    'font.size':   10,
    'figure.dpi':  150,
    'pdf.fonttype': 42,
})

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle('Three Filtered QPE Approaches: Conceptual Comparison',
             fontsize=13, fontweight='bold', y=1.02)

# ── Color palette ─────────────────────────────────────────────
C_BOX    = '#f0f4ff'
C_OUR    = '#e8f5e9'
C_LEE    = '#fff3e0'
C_SAKUMA = '#fce4ec'
C_ARROW  = '#444444'
C_HILITE = '#d62728'

def draw_box(ax, x, y, w, h, text, color, fontsize=9,
             bold=False, highlight=False):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.02",
                         facecolor=color,
                         edgecolor=C_HILITE if highlight else '#888888',
                         linewidth=2.0 if highlight else 1.0)
    ax.add_patch(box)
    fw = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, text,
            ha='center', va='center',
            fontsize=fontsize, fontweight=fw,
            wrap=True,
            multialignment='center')

def draw_arrow(ax, x1, y1, x2, y2, label='', color=C_ARROW):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=1.8))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.02, my, label,
                fontsize=7.5, color=color,
                ha='left', va='center', style='italic')

# ═══════════════════════════════════════════════════════════════
# Panel (a): OUR APPROACH — Spectral Preconditioning
# ═══════════════════════════════════════════════════════════════
ax = axes[0]
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
ax.set_title('(a) Our Approach\nSpectral Preconditioning',
             fontweight='bold', fontsize=11, color='#1f6e1f')

# Boxes
draw_box(ax, 0.1, 0.80, 0.80, 0.12,
         r'Input operator $\rho$', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.60, 0.80, 0.14,
         'Soft-step filter $f(\\lambda)$\napplied to SPECTRUM of $\\rho$',
         C_OUR, fontsize=9, bold=True, highlight=True)

draw_box(ax, 0.1, 0.44, 0.80, 0.12,
         r'Transformed operator $f(\rho)$', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.28, 0.80, 0.12,
         r'QPE with $m_f$ precision qubits', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.10, 0.80, 0.14,
         'Principal subspace\n(eigenvectors unchanged)',
         C_OUR, fontsize=9)

draw_arrow(ax, 0.50, 0.80, 0.50, 0.74)
draw_arrow(ax, 0.50, 0.60, 0.50, 0.56)
draw_arrow(ax, 0.50, 0.44, 0.50, 0.40)
draw_arrow(ax, 0.50, 0.28, 0.50, 0.24)

# Key distinction annotation
ax.text(0.50, 0.01,
        'Filter acts BEFORE QPE\n'
        r'Reduces $m$ by $\Delta m$ bits',
        ha='center', va='bottom', fontsize=8.5,
        color='#1f6e1f', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='#e8f5e9',
                  edgecolor='#1f6e1f', alpha=0.9))

# ═══════════════════════════════════════════════════════════════
# Panel (b): LEE ET AL. (2025) — Filtered QPE (readout)
# ═══════════════════════════════════════════════════════════════
ax = axes[1]
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
ax.set_title('(b) Lee et al. (2025)\nFiltered QPE (Readout Stage)',
             fontweight='bold', fontsize=11, color='#7f4f00')

draw_box(ax, 0.1, 0.80, 0.80, 0.12,
         r'Input operator $\rho$ (unchanged)', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.64, 0.80, 0.12,
         r'Standard QPE with $m$ qubits', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.48, 0.80, 0.12,
         r'Raw phase estimates $\{\hat\phi_k\}$', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.30, 0.80, 0.14,
         'Filter $h(\\hat\\phi)$ applied to\nMEASUREMENT OUTCOMES',
         C_LEE, fontsize=9, bold=True, highlight=True)

draw_box(ax, 0.1, 0.10, 0.80, 0.16,
         'Filtered phase distribution\n(improved spectral resolution\nfor fixed $m$)',
         C_LEE, fontsize=9)

draw_arrow(ax, 0.50, 0.80, 0.50, 0.76)
draw_arrow(ax, 0.50, 0.64, 0.50, 0.60)
draw_arrow(ax, 0.50, 0.48, 0.50, 0.44)
draw_arrow(ax, 0.50, 0.30, 0.50, 0.26)

ax.text(0.50, 0.01,
        'Filter acts AFTER QPE\n'
        r'Improves resolution at fixed $m$',
        ha='center', va='bottom', fontsize=8.5,
        color='#7f4f00', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='#fff3e0',
                  edgecolor='#7f4f00', alpha=0.9))

# ═══════════════════════════════════════════════════════════════
# Panel (c): SAKUMA ET AL. (2026) — QPE-based filtering
# ═══════════════════════════════════════════════════════════════
ax = axes[2]
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
ax.set_title('(c) Sakuma et al. (2026)\nQPE-Based Spectral Filtering',
             fontweight='bold', fontsize=11, color='#880e2f')

draw_box(ax, 0.1, 0.80, 0.80, 0.12,
         r'Input operator $H$ (Hamiltonian)', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.64, 0.80, 0.12,
         r'Initial state $|\psi_0\rangle$ preparation', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.46, 0.80, 0.14,
         'Filter $F(E)$ applied to\nINITIAL STATE overlap\n(state preparation)',
         C_SAKUMA, fontsize=9, bold=True, highlight=True)

draw_box(ax, 0.1, 0.30, 0.80, 0.12,
         r'QPE on filtered state $F|\psi_0\rangle$', C_BOX, fontsize=9)

draw_box(ax, 0.1, 0.10, 0.80, 0.16,
         'Low-energy spectral weights\n(enhanced ground state overlap\nfor Hamiltonian simulation)',
         C_SAKUMA, fontsize=9)

draw_arrow(ax, 0.50, 0.80, 0.50, 0.76)
draw_arrow(ax, 0.50, 0.64, 0.50, 0.60)
draw_arrow(ax, 0.50, 0.46, 0.50, 0.42)
draw_arrow(ax, 0.50, 0.30, 0.50, 0.26)

ax.text(0.50, 0.01,
        'Filter acts ON INITIAL STATE\n'
        r'Enhances overlap, not precision',
        ha='center', va='bottom', fontsize=8.5,
        color='#880e2f', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='#fce4ec',
                  edgecolor='#880e2f', alpha=0.9))

plt.tight_layout()
plt.savefig('step3_filtered_qpe_comparison.pdf',
            bbox_inches='tight')
plt.savefig('step3_filtered_qpe_comparison.png',
            bbox_inches='tight', dpi=200)
plt.close()
print("Comparison schematic saved.")

# ─────────────────────────────────────────────────────────────
# Figure 2: Complexity comparison plot
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

delta_lam = np.logspace(-5, -0.5, 300)

# Precision qubits required
m_raw    = np.ceil(np.log2(1.0 / delta_lam))

# Our approach: m_f = m - Δm, where Δm ≈ log2(1/4w) for w=0.01
w  = 0.01
dm = np.log2(1.0 / (4*w)) * np.ones_like(delta_lam)
m_f = np.maximum(m_raw - dm, 1)

# Lee et al: same m, better resolution from filtering
# (precision requirement unchanged, resolution improved post-hoc)
m_lee = m_raw.copy()  # same number of qubits needed

# Sakuma et al: m required by energy resolution, not gap
# (targets Hamiltonian simulation, precision set by desired energy accuracy)
m_sakuma = m_raw.copy()  # also same precision requirement

ax = axes[0]
ax.semilogx(delta_lam, m_raw, 'k-',  linewidth=2.0,
            label='Raw QPE (no filter)')
ax.semilogx(delta_lam, m_f,   color='#1f6e1f', linewidth=2.0,
            linestyle='-', label='Our approach (spectral precond.)')
ax.semilogx(delta_lam, m_lee, color='#7f4f00', linewidth=1.8,
            linestyle='--', label='Lee et al. (readout filter)')
ax.semilogx(delta_lam, m_sakuma, color='#880e2f', linewidth=1.8,
            linestyle='-.', label='Sakuma et al. (state prep filter)')

ax.fill_between(delta_lam, m_f, m_raw,
                alpha=0.15, color='#1f6e1f',
                label=r'Precision saving ($\Delta m$)')

ax.set_xlabel(r'Spectral gap $\Delta_\lambda$')
ax.set_ylabel('Required precision qubits $m$')
ax.set_title('(a) Precision Requirements\nThree approaches compared')
ax.legend(fontsize=8.5, frameon=True, loc='upper right')
ax.grid(alpha=0.3)
ax.set_xlim([1e-5, 3e-1])

# Panel (b): depth comparison
ax2 = axes[1]
alpha_our    = 0.35   # our corrected α
alpha_others = 1.00   # Lee/Sakuma use standard QPE depth

depth_raw    = 2**(alpha_others * m_raw)
depth_ours   = 2**(alpha_our   * m_f)
depth_lee    = 2**(alpha_others * m_lee)    # same depth, better resolution
depth_sakuma = 2**(alpha_others * m_sakuma) # same depth, targeted to H sim

ax2.loglog(delta_lam, depth_raw,    'k-',  linewidth=2.0,
           label='Raw QPE')
ax2.loglog(delta_lam, depth_ours,   color='#1f6e1f', linewidth=2.0,
           label='Our approach')
ax2.loglog(delta_lam, depth_lee,    color='#7f4f00', linewidth=1.8,
           linestyle='--', label='Lee et al.')
ax2.loglog(delta_lam, depth_sakuma, color='#880e2f', linewidth=1.8,
           linestyle='-.', label='Sakuma et al.')

ax2.fill_between(delta_lam, depth_ours, depth_raw,
                 alpha=0.12, color='#1f6e1f',
                 label='Circuit depth saved')

ax2.set_xlabel(r'Spectral gap $\Delta_\lambda$')
ax2.set_ylabel('Circuit depth (log scale)')
ax2.set_title('(b) Circuit Depth\nOnly our approach reduces depth')
ax2.legend(fontsize=8.5, frameon=True, loc='upper right')
ax2.grid(True, which='both', alpha=0.3)
ax2.set_xlim([1e-5, 3e-1])

plt.tight_layout()
plt.savefig('step3_complexity_comparison.pdf',
            bbox_inches='tight')
plt.savefig('step3_complexity_comparison.png',
            bbox_inches='tight', dpi=200)
plt.close()
print("Complexity comparison figure saved.")
