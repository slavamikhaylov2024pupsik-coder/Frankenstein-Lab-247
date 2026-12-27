import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulation of synaptic crystal: substrate degradation (A) and energy generation (non-A)
# System: dS/dt = -k1 * S (degradation), dE/dt = k2 * S - k3 * E (energy and relaxation)

def system_dynamics(y, t, k1, k2, k3, field_strength):
    S, E, P = y # Substrate, Energy, Polarization (tactile)
    # k1: degradation rate
    # field_strength: external magnetic field influence on stability
    dSdt = -k1 * S * (1 / (1 + field_strength))
    dEdt = k2 * S - k3 * E
    dPdt = k3 * E * np.sin(t) - 0.1 * P # Oscillatory stiffness/fluidity
    return [dSdt, dEdt, dPdt]

# Parameters
t = np.linspace(0, 100, 100)
params = {
    "k1_degradation": 0.05,
    "k2_conversion": 0.12,
    "k3_relaxation": 0.08,
    "magnetic_field": 0.55 # Tesla
}

y0 = [1.0, 0.0, 0.1] # Initial conditions: S=1, E=0, P=0.1
sol = odeint(system_dynamics, y0, t, args=(params["k1_degradation"], params["k2_conversion"], params["k3_relaxation"], params["magnetic_field"]))

# Molecular analysis using RDKit
active_site_smiles = "C1=CC2=C(C=C1)N(C3=CC=CC=C3)C4=C2C=CC=C4.[N]#[N]"
mol = Chem.MolFromSmiles(active_site_smiles)
mol_weight = Descriptors.MolWt(mol) if mol else 0

# Efficiency calculation (Thermodynamic limit check)
theoretical_max_e = y0[0] * (params["k2_conversion"] / params["k3_relaxation"])
efficiency_base = (sol[:, 1].max() / theoretical_max_e) * 100

# Data preparation for manual table printing (replacing pandas)
headers = ["Parameter", "Value", "Ontological Note"]
data = [
    ["Substrate Life (T50)", f"{t[np.where(sol[:,0] < 0.5)[0][0]]:.2f} s", "Degradation rate"],
    ["Peak Energy Output", f"{sol[:, 1].max():.4f} J", "Energy from breakdown"],
    ["Tactile Adaptivity", f"{sol[:, 2].std():.4f} rad", "SE(3) Equivariance flux"],
    ["Magnetic Stability", f"{params['magnetic_field']} T", "D1 Low-field constraint"],
    ["Active Site Mass", f"{mol_weight:.2f} u", "RDKit Descriptor"],
    ["System Efficiency", f"{efficiency_base:.2f} %", "Thermodynamic limit < 95%"]
]

# Print Table
print("--- GLSC Device Validation Report ---")
print(f"{headers[0]:<25} | {headers[1]:<15} | {headers[2]}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<25} | {row[1]:<15} | {row[2]}")

print(f"\nTarget SMILES for Active Site: {active_site_smiles}")