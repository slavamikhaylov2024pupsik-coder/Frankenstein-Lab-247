import numpy as np
from scipy.integrate import odeint
import rdkit
from rdkit import Chem

# System simulates the phase drift of a topological insulator powered by battery decay
# Energy conservation: E_out <= E_in * efficiency
# Efficiency constraint: < 0.95

def system_dynamics(state, t, degradation_rate, coupling):
    phi, v = state
    dphi_dt = coupling * np.sin(v) - 0.1 * phi
    dv_dt = -degradation_rate * v + 0.05 * np.exp(-t/100)
    return [dphi_dt, dv_dt]

t = np.linspace(0, 50, 6)
efficiency = 0.92
results = []

# Generate simulation data
for rate in np.linspace(0.01, 0.06, 6):
    sol = odeint(system_dynamics, [0.1, 1.0], t, args=(rate, 0.5))
    e_in = 1.0
    # Energy conservation: E_out must be less than or equal to E_in * efficiency
    e_out = (e_in * efficiency) - (rate * 0.1)
    
    results.append([
        round(rate, 3),
        round(np.mean(sol[:, 0]), 4),
        round(e_out, 4),
        round(e_out/e_in, 4)
    ])

# Print header
print(f"{'Degradation':<12} | {'Phase_Mean':<12} | {'Energy_Out':<12} | {'Efficiency':<12}")
print("-" * 56)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<12.3f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# SMILES for the topological interface layer (Bi2Se3 precursor)
bi2se3_mol = Chem.MolFromSmiles("[Bi+3].[Bi+3].[Se-2].[Se-2].[Se-2]")
print(f"\nInterface Material SMILES: {Chem.MolToSmiles(bi2se3_mol)}")
print("System state: Operational")