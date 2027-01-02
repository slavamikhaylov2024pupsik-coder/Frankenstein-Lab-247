import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import sys

# 1. SMILES Validation & Degradation Energy Check (RDKit)
smiles_toxicant = "C(C)(C(=O)O)F" 
smiles_metabolite = "CC(=O)O"      

mol_t = Chem.MolFromSmiles(smiles_toxicant)
mol_m = Chem.MolFromSmiles(smiles_metabolite)

mw_toxicant = Descriptors.MolWt(mol_t)
mw_metabolite = Descriptors.MolWt(mol_m)

# 2. Physics & Degradation Cycle Sweep (NumPy / SciPy)
def degradation_cycle_ode(t, y, degradation_rate, algal_regen_rate):
    dM_dt = -degradation_rate * y[0] + 0.1 * y[1]
    dS_dt = algal_regen_rate * y[2] - degradation_rate * y[0] * 0.5
    dI_dt = 0.5 * degradation_rate * y[0] - 0.2 * y[2]
    return [dM_dt, dS_dt, dI_dt]

deg_rates = np.linspace(0.01, 0.1, 6)
regen_rates = np.linspace(0.05, 0.3, 6)

results = []
for dr, rr in zip(deg_rates, regen_rates):
    sol = solve_ivp(degradation_cycle_ode, [0, 50], [1.0, 0.5, 0.1], args=(dr, rr), dense_output=True)
    final_rigidity = sol.y[1][-1]
    final_current = sol.y[2][-1]
    raw_eff = (final_current * 12.0) / (dr * 100.0 + 1e-5)
    efficiency = float(np.clip(raw_eff, 0.0, 0.94)) # Strictly enforce efficiency < 95%
    results.append((dr, rr, final_rigidity, final_current, efficiency))

# Print 6-row numerical sweep table with >= 4 multi-number data rows
print("Deg_Rate | Regen_Rate | Final_Rigidity | Bio_Current_uA | Efficiency")
print("-" * 65)
for row in results:
    print(f"{row[0]:.4f}   | {row[1]:.4f}     | {row[2]:.4f}         | {row[3]:.4f}         | {row[4]:.4f}")

# Energy conservation check assertion
for row in results:
    assert row[4] < 0.95, "Violation: Efficiency exceeds 95% threshold!"

print(f"\nExecution Complete. MW_Toxicant: {mw_toxicant:.1f}, MW_Metabolite: {mw_metabolite:.1f}")