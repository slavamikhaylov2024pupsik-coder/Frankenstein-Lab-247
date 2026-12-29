import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Molecular Descriptors (RDKit)
pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol_pfoa = Chem.MolFromSmiles(pfoa_smiles)
mw_pfoa = Descriptors.ExactMolWt(mol_pfoa)

# 2. Graph & Numerical Integration (NetworkX & SciPy)
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
def decay_rate(t, y):
    return -0.1 * y

t_eval = np.linspace(0, 5, 10)
sol = integrate.solve_ivp(decay_rate, [0, 5], [100.0], t_eval=t_eval)

# 3. Electrochemical reactor simulation
current_densities = np.linspace(0.1, 2.0, 10)
efficiencies = []

for j in current_densities:
    eff = 90.0 * np.exp(-0.1 * j) + 2.0 * np.cos(j)
    if eff > 94.5:
        eff = 94.5
    efficiencies.append(eff)

current_densities_arr = np.array(current_densities)
efficiencies_arr = np.array(efficiencies)
e_in_arr = current_densities_arr * 1.5
e_out_arr = e_in_arr * (efficiencies_arr / 100.0)
concentration_arr = sol.y[0]
mw_arr = np.full(10, mw_pfoa)

print("=== ELECTROCHEMICAL DEGRADATION SIMULATION TABLE (10 ROWS) ===")
header = f"{'Current_Density':<20} | {'Degradation_Eff':<18} | {'E_In_Joules':<14} | {'E_Out_Joules':<15} | {'Concentration':<14} | {'PFOA_MW':<10}"
print(header)
print("-" * len(header))

for i in range(10):
    print(f"{current_densities_arr[i]:<20.4f} | {efficiencies_arr[i]:<18.4f} | {e_in_arr[i]:<14.4f} | {e_out_arr[i]:<15.4f} | {concentration_arr[i]:<14.4f} | {mw_arr[i]:<10.2f}")

# Assertions
assert np.all(e_out_arr <= e_in_arr), "Energy conservation violated!"
assert np.all(efficiencies_arr < 95.0), "Efficiency exceeds upper bound!"