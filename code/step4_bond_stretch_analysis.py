"""
step4_bond_stretch_analysis.py

Bond-stretch molecular analysis for spectral preconditioning paper.

Computes for LiH (and optionally BeH2) across bond lengths:
  1. Natural occupation spectrum from FCI 1-RDM (via PySCF)
  2. Boundary spectral gap Δλ vs bond length
  3. Amplified gap Δf and bit saving Δm vs bond length
  4. QPE circuit depth compression vs bond length
  5. Principal angle diagnostics

Physical motivation:
  - At equilibrium, molecular gaps are moderate
  - Near dissociation, frontier orbital occupations converge
    → gap closes → near-degenerate regime
  - This is precisely where spectral preconditioning is
    most valuable, and it arises from real quantum chemistry
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import subspace_angles
from scipy.stats import linregress

# PySCF
from pyscf import gto, scf, fci, ao2mo

plt.rcParams.update({
    'font.family': 'serif',
    'font.size':   11,
    'axes.labelsize': 12,
    'figure.dpi':  150,
    'pdf.fonttype': 42,
    'savefig.dpi': 300,
})

# ─────────────────────────────────────────────────────────────
# Core spectral functions
# ─────────────────────────────────────────────────────────────

def soft_step(x, tau, w):
    return 1.0 / (1.0 + np.exp(-(x - tau) / w))

def compute_filtered_gap(lam_sorted, R, w):
    """
    Apply soft-step filter and return amplified gap Δf.
    lam_sorted: eigenvalues in descending order
    """
    tau = 0.5 * (lam_sorted[R-1] + lam_sorted[R])
    f_lam = soft_step(lam_sorted, tau, w)
    Dlam = lam_sorted[R-1] - lam_sorted[R]
    Df   = f_lam[R-1] - f_lam[R]
    return Dlam, Df, f_lam, tau

def required_bits(gap):
    return int(np.ceil(np.log2(1.0 / max(gap, 1e-15))))

def principal_angle_max(lam, f_lam, R):
    """Maximum principal angle between raw and filtered top-R subspaces."""
    # For diagonal operators, eigenvectors are standard basis vectors
    # Perturbation from filtering is zero in exact arithmetic
    # We compute numerically for completeness
    n = len(lam)
    idx_raw  = np.argsort(lam)[::-1][:R]
    idx_filt = np.argsort(f_lam)[::-1][:R]
    U_raw  = np.eye(n)[:, idx_raw]
    U_filt = np.eye(n)[:, idx_filt]
    if set(idx_raw) == set(idx_filt):
        return 0.0
    angles = subspace_angles(U_raw, U_filt)
    return float(np.max(angles))

# ─────────────────────────────────────────────────────────────
# PySCF: LiH natural occupations via FCI
# ─────────────────────────────────────────────────────────────

def lih_natural_occupations(bond_length, basis='sto-3g'):
    """
    Compute LiH natural orbital occupations via FCI/RHF.

    Natural occupations = eigenvalues of the 1-particle
    reduced density matrix (1-RDM) from FCI ground state.
    These are the physical observable used in qPCA for
    molecular electronic structure.

    Returns: sorted occupations (descending), normalised to sum=1
    """
    mol = gto.Mole()
    mol.atom = f'Li 0 0 0; H 0 0 {bond_length}'
    mol.basis = basis
    mol.charge = 0
    mol.spin = 0
    mol.verbose = 0
    mol.build()

    # RHF
    mf = scf.RHF(mol)
    mf.kernel()

    # FCI on RHF orbitals
    nao   = mol.nao_nr()
    nelec = mol.nelectron
    h1e   = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri   = ao2mo.kernel(mol, mf.mo_coeff, compact=False)
    eri   = eri.reshape(nao, nao, nao, nao)

    cisolver = fci.FCI(mol, mf.mo_coeff)
    e_fci, civec = cisolver.kernel()

    # 1-RDM from FCI
    dm1 = cisolver.make_rdm1(civec, nao, nelec)

    # Natural occupations = eigenvalues of 1-RDM
    occ = np.linalg.eigvalsh(dm1)
    occ = np.sort(np.abs(occ))[::-1]

    # Normalise to unit trace
    occ = occ / occ.sum()

    return occ, e_fci

def beh2_natural_occupations(bond_length, basis='sto-3g'):
    """
    BeH2 natural occupations (linear geometry).
    Larger system than LiH, better demonstrates scalability.
    """
    mol = gto.Mole()
    mol.atom = f'Be 0 0 0; H 0 0 {bond_length}; H 0 0 -{bond_length}'
    mol.basis = basis
    mol.charge = 0
    mol.spin = 0
    mol.verbose = 0
    mol.build()

    mf = scf.RHF(mol)
    mf.kernel()

    nao   = mol.nao_nr()
    nelec = mol.nelectron
    h1e   = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri   = ao2mo.kernel(mol, mf.mo_coeff, compact=False)
    eri   = eri.reshape(nao, nao, nao, nao)

    cisolver = fci.FCI(mol, mf.mo_coeff)
    e_fci, civec = cisolver.kernel()
    dm1 = cisolver.make_rdm1(civec, nao, nelec)

    occ = np.linalg.eigvalsh(dm1)
    occ = np.sort(np.abs(occ))[::-1]
    occ = occ / occ.sum()

    return occ, e_fci

# ─────────────────────────────────────────────────────────────
# Main bond-stretch sweep
# ─────────────────────────────────────────────────────────────

def bond_stretch_analysis(molecule='lih',
                          bond_lengths=None,
                          R=2,
                          widths=None,
                          basis='sto-3g'):
    """
    Full bond-stretch sweep for a molecule.

    For each bond length:
      - Compute natural occupations (FCI 1-RDM)
      - Compute raw gap Δλ
      - For each width w: compute Δf, Δm, circuit metrics
      - Record all diagnostics
    """
    if bond_lengths is None:
        bond_lengths = np.linspace(1.0, 5.0, 20)

    if widths is None:
        widths = [0.005, 0.02, 0.05, 0.08, 0.12]

    results = []

    print(f"\n{'='*60}")
    print(f"Bond-stretch analysis: {molecule.upper()}")
    print(f"Bond lengths: {bond_lengths[0]:.2f} – {bond_lengths[-1]:.2f} Å")
    print(f"R = {R}, basis = {basis}")
    print(f"{'='*60}")

    for bl in bond_lengths:
        print(f"\n  Bond length = {bl:.3f} Å", end='  ')

        try:
            if molecule == 'lih':
                occ, e_fci = lih_natural_occupations(bl, basis)
            elif molecule == 'beh2':
                occ, e_fci = beh2_natural_occupations(bl, basis)
            else:
                raise ValueError(f"Unknown molecule: {molecule}")

        except Exception as ex:
            print(f"[SKIPPED: {ex}]")
            continue

        # Ensure enough eigenvalues
        if len(occ) <= R:
            print(f"[SKIPPED: only {len(occ)} orbitals, need R+1={R+1}]")
            continue

        Dlam = occ[R-1] - occ[R]
        if Dlam <= 0:
            print(f"[SKIPPED: Δλ={Dlam:.3e} ≤ 0]")
            continue

        m_raw = required_bits(Dlam)
        print(f"Δλ={Dlam:.3e}  m={m_raw}", end='')

        for w in widths:
            Dlam_out, Df, f_lam, tau = compute_filtered_gap(occ, R, w)
            Dm    = float(np.log2(Df / Dlam)) if Df > Dlam else 0.0
            m_f   = required_bits(Df)
            theta = principal_angle_max(occ, f_lam, R)

            # Depth estimates (corrected circuit, α≈0.271 from LiH calibration)
            alpha     = 0.271
            depth_raw  = int(2**(alpha * m_raw + 4.265))
            depth_filt = int(2**(alpha * m_f   + 4.265))
            cx_raw     = m_raw  * (m_raw + 1)   # O(m²) from QFT
            cx_filt    = m_f    * (m_f   + 1)

            results.append({
                'molecule':       molecule,
                'bond_length':    bl,
                'energy_fci':     e_fci,
                'n_orbitals':     len(occ),
                'R':              R,
                'width':          w,
                'Dlambda':        Dlam,
                'Df':             Df,
                'Delta_m':        Dm,
                'm_raw':          m_raw,
                'm_filtered':     m_f,
                'compression':    m_f / m_raw if m_raw > 0 else 1.0,
                'depth_raw':      depth_raw,
                'depth_filtered': depth_filt,
                'cx_raw':         cx_raw,
                'cx_filtered':    cx_filt,
                'depth_compression': depth_raw / max(depth_filt, 1),
                'max_principal_angle': theta,
                'tau':            tau,
            })

        print(f"  [OK]")

    df = pd.DataFrame(results)
    return df

# ─────────────────────────────────────────────────────────────
# Publication figures
# ─────────────────────────────────────────────────────────────

def plot_bond_stretch_figures(df, molecule='lih',
                              output_dir='./'):
    """
    Generate all bond-stretch publication figures.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # Use fixed width for main figures
    w_main  = 0.005
    df_main = df[df['width'] == w_main].copy()

    colors_w = {
        0.005: '#1f77b4',
        0.020: '#ff7f0e',
        0.050: '#2ca02c',
        0.080: '#9467bd',
        0.120: '#d62728',
    }
    mol_label = molecule.upper()
    if molecule == 'beh2':
        mol_label = 'BeH$_2$'

    # ── Figure A: 4-panel main figure ────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    panels    = ['(a)', '(b)', '(c)', '(d)']

    # Panel (a): FCI energy vs bond length
    ax = axes[0, 0]
    ax.plot(df_main['bond_length'], df_main['energy_fci'],
            'k-o', linewidth=2, markersize=5)
    ax.set_xlabel('Bond length (Å)')
    ax.set_ylabel('FCI energy (a.u.)')
    ax.set_title(f'{mol_label}: Ground state energy')
    ax.text(-0.18, 1.05, panels[0], transform=ax.transAxes,
            fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3)

    # Panel (b): Δλ vs bond length
    ax = axes[0, 1]
    ax.semilogy(df_main['bond_length'], df_main['Dlambda'],
                'k-o', linewidth=2, markersize=5,
                label=r'$\Delta_\lambda$ (raw)')

    # Overlay Δf for each width
    for w in [0.005, 0.02, 0.05]:
        df_w = df[df['width'] == w]
        ax.semilogy(df_w['bond_length'], df_w['Df'],
                    linestyle='--', color=colors_w[w],
                    linewidth=1.5, label=f'$\\Delta_f$ (w={w})')

    ax.set_xlabel('Bond length (Å)')
    ax.set_ylabel('Spectral gap')
    ax.set_title(f'{mol_label}: Gap collapse near dissociation')
    ax.legend(fontsize=8, frameon=False)
    ax.text(-0.18, 1.05, panels[1], transform=ax.transAxes,
            fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3, which='both')

    # Panel (c): Δm vs bond length for all widths
    ax = axes[1, 0]
    for w in df['width'].unique():
        df_w = df[df['width'] == w]
        ax.plot(df_w['bond_length'], df_w['Delta_m'],
                marker='o', markersize=4,
                color=colors_w.get(w, 'gray'),
                linewidth=1.8,
                label=f'w={w}')

    ax.set_xlabel('Bond length (Å)')
    ax.set_ylabel(r'Bit saving $\Delta m$')
    ax.set_title(f'{mol_label}: Precision reduction vs bond length')
    ax.legend(fontsize=8, frameon=False)
    ax.text(-0.18, 1.05, panels[2], transform=ax.transAxes,
            fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)

    # Panel (d): depth compression vs bond length
    ax = axes[1, 1]
    for w in df['width'].unique():
        df_w = df[df['width'] == w]
        ax.plot(df_w['bond_length'], df_w['depth_compression'],
                marker='o', markersize=4,
                color=colors_w.get(w, 'gray'),
                linewidth=1.8,
                label=f'w={w}')

    ax.axhline(1.0, color='black', linestyle='--',
               linewidth=1.0, label='No compression')
    ax.set_xlabel('Bond length (Å)')
    ax.set_ylabel(r'Depth compression $D_{\rm raw}/D_{\rm filt}$')
    ax.set_title(f'{mol_label}: Hardware savings vs bond length')
    ax.legend(fontsize=8, frameon=False)
    ax.text(-0.18, 1.05, panels[3], transform=ax.transAxes,
            fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0.5)

    fig.tight_layout()
    tag = molecule
    fig.savefig(f'{output_dir}/step4_{tag}_bond_stretch.pdf',
                bbox_inches='tight')
    fig.savefig(f'{output_dir}/step4_{tag}_bond_stretch.png',
                bbox_inches='tight', dpi=200)
    plt.close(fig)
    print(f"\nMain figure saved: step4_{tag}_bond_stretch.pdf")

    # ── Figure B: Natural occupation spectrum at 3 bond lengths ──
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # Select representative bond lengths
    bls_all = df_main['bond_length'].unique()
    bl_eq   = bls_all[np.argmin(df_main['energy_fci'].values)]  # equilibrium
    bl_mid  = bls_all[len(bls_all)//2]
    bl_diss = bls_all[-1]

    from pyscf import gto, scf, fci, ao2mo
    fn = lih_natural_occupations if molecule == 'lih' else beh2_natural_occupations

    for i, (bl, label) in enumerate(zip(
            [bl_eq, bl_mid, bl_diss],
            ['Equilibrium', 'Intermediate', 'Near dissociation'])):

        ax  = axes[i]
        try:
            occ, _ = fn(bl)
            Dlam   = occ[R-1] - occ[R]
            tau    = 0.5*(occ[R-1] + occ[R])
            f_occ  = soft_step(occ, tau, 0.005)

            ax.semilogy(range(len(occ)), occ, 'o-',
                        color='#1f77b4', linewidth=2,
                        markersize=6, label='Raw')
            ax.semilogy(range(len(f_occ)), f_occ, 's--',
                        color='#d62728', linewidth=2,
                        markersize=6, label='Filtered (w=0.005)')
            ax.axvline(R - 0.5, color='black',
                       linestyle=':', linewidth=1.2)

            ax.set_title(f'{label}\n'
                         f'$R$ = {bl:.2f} Å, '
                         f'$\\Delta_\\lambda$ = {Dlam:.2e}',
                         fontsize=9)
            ax.set_xlabel('Orbital index')
            if i == 0:
                ax.set_ylabel('Natural occupation')
            ax.legend(fontsize=8, frameon=False)
            ax.grid(alpha=0.3, which='both')
        except Exception as e:
            ax.text(0.5, 0.5, f'Error:\n{str(e)[:40]}',
                    transform=ax.transAxes, ha='center')

    fig.suptitle(f'{mol_label}: Natural occupation spectra '
                 f'at three bond lengths',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig(f'{output_dir}/step4_{tag}_spectra.pdf',
                bbox_inches='tight')
    fig.savefig(f'{output_dir}/step4_{tag}_spectra.png',
                bbox_inches='tight', dpi=200)
    plt.close(fig)
    print(f"Spectra figure saved: step4_{tag}_spectra.pdf")

    return df_main

# ─────────────────────────────────────────────────────────────
# Summary statistics
# ─────────────────────────────────────────────────────────────

def print_summary(df, molecule):
    print(f"\n{'='*60}")
    print(f"SUMMARY: {molecule.upper()} bond-stretch results")
    print(f"{'='*60}")

    df_w = df[df['width'] == 0.005]

    print(f"\n{'Bond(Å)':<10} {'Δλ':<12} {'Δf':<12} "
          f"{'Δm':<8} {'m_raw':<8} {'m_f':<8} {'Depth compress.'}")
    print("-"*70)

    for _, row in df_w.iterrows():
        print(f"{row['bond_length']:<10.3f} "
              f"{row['Dlambda']:<12.3e} "
              f"{row['Df']:<12.3e} "
              f"{row['Delta_m']:<8.2f} "
              f"{row['m_raw']:<8.0f} "
              f"{row['m_filtered']:<8.0f} "
              f"{row['depth_compression']:<.2f}×")

    max_dm  = df_w['Delta_m'].max()
    max_dc  = df_w['depth_compression'].max()
    max_bl  = df_w.loc[df_w['Delta_m'].idxmax(), 'bond_length']

    print(f"\nMax Δm = {max_dm:.2f} bits at R = {max_bl:.2f} Å")
    print(f"Max depth compression = {max_dc:.2f}× at R = {max_bl:.2f} Å")

# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    import os
    os.makedirs('./', exist_ok=True)

    # ── LiH sweep ────────────────────────────────────────────
    bond_lengths_lih = np.array([
        1.0, 1.2, 1.4, 1.6, 1.8, 2.0,
        2.2, 2.5, 2.8, 3.0, 3.5, 4.0, 4.5, 5.0
    ])

    df_lih = bond_stretch_analysis(
        molecule='lih',
        bond_lengths=bond_lengths_lih,
        R=2,
        widths=[0.005, 0.02, 0.05, 0.08, 0.12],
        basis='sto-3g'
    )

    df_lih.to_csv('step4_lih_bond_stretch.csv',
                  index=False)
    print_summary(df_lih, 'lih')
    plot_bond_stretch_figures(df_lih, molecule='lih')

    # ── BeH2 sweep ───────────────────────────────────────────
    bond_lengths_beh2 = np.array([
        1.0, 1.2, 1.4, 1.6, 1.8, 2.0,
        2.2, 2.5, 2.8, 3.0, 3.5, 4.0
    ])

    try:
        df_beh2 = bond_stretch_analysis(
            molecule='beh2',
            bond_lengths=bond_lengths_beh2,
            R=2,
            widths=[0.005, 0.02, 0.05, 0.08, 0.12],
            basis='sto-3g'
        )
        df_beh2.to_csv(
            'step4_beh2_bond_stretch.csv',
            index=False)
        print_summary(df_beh2, 'beh2')
        plot_bond_stretch_figures(df_beh2, molecule='beh2')

    except Exception as e:
        print(f"\nBeH2 skipped: {e}")

    print("\n" + "="*60)
    print("Step 4 complete. All figures and CSVs saved.")
    print("="*60)

if __name__ == '__main__':
    main()
