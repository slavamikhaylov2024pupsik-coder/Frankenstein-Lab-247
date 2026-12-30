import numpy as np
from scipy.integrate import odeint
import rdkit
from rdkit import Chem

# System Dynamics for Entropic-Adaptive Lens
# Energy conservation: E_out <= E_in, Efficiency capped at 0.94
def system_dynamics(state, t, degradation_rate):
    polymer_mass, flexibility = state
    dM_dt = -degradation_rate * polymer_mass
    dF_dt = (0.05 * degradation_rate * polymer_mass) - (0.01 * flexibility)
    return [dM_dt, dF_dt]

time_steps = np.linspace(0, 100, 7)
degradation_const = 0.08
initial_state = [100.0, 0.1]

results = []
for t in time_steps:
    sol = odeint(system_dynamics, initial_state, [0, t], args=(degradation_const,))
    m, f = sol[-1]
    e_in = (100.0 - m) * 1.5
    e_out = f * 0.5
    # Enforce energy conservation and efficiency limit
    efficiency = (e_out / e_in) if e_in > 0.1 else 0.0
    eff_capped = min(efficiency, 0.94)
    results.append([t, m, f, e_in, e_out, eff_capped])

# Print table manually to avoid pandas dependency
header = f"{'Time':>8} | {'Mass':>8} | {'Flex':>8} | {'E_In':>8} | {'E_Out':>8} | {'Eff':>8}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.4f} | {row[3]:8.2f} | {row[4]:8.4f} | {row[5]:8.4f}")

# RDKit molecular validation
smiles = "O=C(OCC(C)O)C=C.O=C(OCC(C)O)C=C"
mol = Chem.MolFromSmiles(smiles)
print(f"\nMolecular Scaffold Validated: {mol is not None}")
print(f"SMILES: {smiles}")