import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.stats import linregress

def simulate_thermodynamic_cycle(steps=6):
    efficiency = 0.85
    e_in_base = 0.05
    results = []
    
    for t in range(steps):
        e_in = e_in_base * (t + 1)
        e_out = e_in * efficiency
        conductance = 1e-9 * (1 + (t * 0.1))
        potential = np.sqrt(e_out) * 0.1
        # Entropy production calculation
        entropy = (e_in - e_out) / 300.0
        
        results.append([t, e_in, e_out, conductance, potential, entropy])
    return results

data = simulate_thermodynamic_cycle(6)

print(f"{'Step':<5} | {'E_In(J)':<8} | {'E_Out(J)':<8} | {'Cond(S)':<10} | {'Pot(V)':<8} | {'Ent(J/K)':<8}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<5} | {row[1]:.4f}   | {row[2]:.4f}   | {row[3]:.2e}   | {row[4]:.4f}   | {row[5]:.6f}")

smiles = "CC(C1=CC=CC=C1)C"
mol = Chem.MolFromSmiles(smiles)
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\nSubstrate: {smiles}")
    print(f"Molecular Weight: {mw:.2f} g/mol")

val = 10 * b2.volt
print(f"Brian2 Unit Check: {val}")

slope, intercept, r_value, p_value, std_err = linregress([r[0] for r in data], [r[2] for r in data])
print(f"Thermodynamic Trend Correlation: {r_value:.4f}")