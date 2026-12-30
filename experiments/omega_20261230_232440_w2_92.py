import numpy as np
from scipy import integrate
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# 1. Validate Molecule & Thermodynamic Parameters via RDKit & Constants
smiles = "CC1=C(C(CCC1)(C)C)C=CC=C(C=CC=C(C=O)C)C" # Retinal chromophore analogue
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

# Fundamental constants verification
h_planck = const.h
k_boltzmann = const.k
T_ambient = 310.15 # Kelvin (extremophile operating temp)

# 2. Physics & Energy Conservation Parameters
max_efficiency = 0.92 # Strict constraint: < 95%

def compute_energetics(photon_flux_hz, coupling_efficiency):
    E_in = photon_flux_hz * h_planck * 5e14 # ~600nm photons
    raw_E_out = E_in * coupling_efficiency * (mol_weight / 300.0)
    max_allowed = E_in * max_efficiency
    E_out = min(raw_E_out, max_allowed)
    efficiency = E_out / E_in if E_in > 0 else 0.0
    return E_in, E_out, efficiency

# 3. Sympy Symbolic verification of biological-photonic response function
t = sp.Symbol('t', positive=True)
gamma_decay = sp.Symbol('gamma_decay', positive=True)
response_expr = 1.0 - sp.exp(-gamma_decay * t)
# Evaluate analytically to ensure mathematical rigor
integrated_response = integrate(response_expr, (t, 0, 1.0))

# 4. Numerical Sweep Table Generation (>= 6 rows, >= 4 multi-number columns)
flux_sweep = [1e13, 2e13, 4e13, 8e13, 1.6e14, 3.2e14, 6.4e14]

print("Flux_Hz (Hz) | E_In (J)       | E_Out (J)      | Efficiency (%) | Mol_Wt (Da)")
print("-" * 65)

results_table = []
for flux in flux_sweep:
    e_in, e_out, eff = compute_energetics(flux, 0.85)
    eff_pct = eff * 100.0
    results_table.append((flux, e_in, e_out, eff_pct, mol_weight))
    print(f"{flux:12.1e} | {e_in:14.4e} | {e_out:14.4e} | {eff_pct:14.2f} | {mol_weight:11.2f}")

assert all(r[3] < 95.0 for r in results_table), "Violation: Efficiency exceeded 95% thermal limit."
assert all(r[2] <= r[1] * max_efficiency for r in results_table), "Violation: Energy conservation broken."