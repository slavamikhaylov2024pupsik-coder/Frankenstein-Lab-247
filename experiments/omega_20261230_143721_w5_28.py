import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Chemical Validation of Metabolic Core Ligand
smiles_core = "CC(=O)SCCNC(=O)CCNC(=O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@H]([C@H](O)[C@@H]1O)N1C=NC2=C(N)N=CN=C12"
mol = Chem.MolFromSmiles(smiles_core)
assert mol is not None, "Invalid SMILES structure"
mw = Descriptors.MolWt(mol)

# 2. Numerical Integration for Coordinated Dynamics
def system_ode(y, t):
    v, I = y
    dvdt = (I - v) / 0.01
    dIdt = -0.05 * I
    return [dvdt, dIdt]

t_span = np.linspace(0, 0.1, 100)
sol = integrate.odeint(system_ode, [0.1, 0.5], t_span)

# 3. Thermodynamic & Energy Conservation Sweep
def simulate_sweep():
    inputs = np.linspace(10.0, 60.0, 8)
    results = []
    for e_in in inputs:
        # Efficiency constrained to < 95% and E_out <= E_in
        raw_eff = 0.7 + 0.25 * (1.0 - np.exp(-e_in / 50.0))
        efficiency = min(raw_eff, 0.949) 
        e_out = e_in * efficiency
        entropy_gen = (e_in - e_out) / 300.0
        results.append((e_in, e_out, efficiency, entropy_gen))
    return results

sweep_data = simulate_sweep()

# 4. Output Formatting
print(f"Metabolic Core MW: {mw:.2f} g/mol")
print(f"System Dynamics Integration Complete. Final State: {sol[-1]}")
print("-" * 60)
print(f"{'E_in (J)':>10} | {'E_out (J)':>10} | {'Efficiency':>10} | {'Entropy':>10}")
print("-" * 60)
for row in sweep_data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.4f} | {row[3]:10.4f}")
print("-" * 60)
print("Simulation process concluded successfully.")