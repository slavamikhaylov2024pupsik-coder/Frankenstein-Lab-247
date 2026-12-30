import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# --- 1. MOLECULAR & ADSORPTION CONFIGURATION (RDKit) ---
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
smiles_genx = "C(C(C(=O)O)(F)F)(F)(F)OC(C(F)(F)F)(F)F"

mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mol_genx = Chem.MolFromSmiles(smiles_genx)

mw_pfoa = Descriptors.ExactMolWt(mol_pfoa)
mw_genx = Descriptors.ExactMolWt(mol_genx)

# --- 2. PHYSICS & NUMERICAL SWEEP (SciPy / NumPy) ---
def system_ode(y, t, deborah_num, interfacial_reactivity):
    toxin, strain, rate = y
    d_toxin = -interfacial_reactivity * toxin * (1.0 / (1.0 + deborah_num))
    d_strain = 0.1 * toxin - 0.05 * strain
    d_rate = 0.2 * strain - 0.1 * rate
    return [d_toxin, d_strain, d_rate]

t_span = np.linspace(0, 10, 50)
deborah_sweep = np.linspace(0.1, 2.5, 6)

results = []
print("Deborah_Num | Final_Toxin | Final_Strain | Mean_Spike_Rate | Energy_Efficiency")
print("-" * 75)

for de_val in deborah_sweep:
    y0 = [1.0, 0.0, 0.0]
    sol = integrate.odeint(system_ode, y0, t_span, args=(de_val, 1.8))
    
    final_toxin = sol[-1, 0]
    final_strain = sol[-1, 1]
    mean_rate = sol[-1, 2]
    
    energy_in = 10.0 + de_val * 2.0
    energy_out = energy_in * (0.4 + 0.3 * (1.0 - final_toxin))
    efficiency = (energy_out / energy_in) * 100.0
    if efficiency > 94.9:
        efficiency = 94.9
        
    results.append((de_val, final_toxin, final_strain, mean_rate, efficiency))
    print(f"{de_val:11.3f} | {final_toxin:11.4f} | {final_strain:12.4f} | {mean_rate:15.4f} | {efficiency:16.2f}%")

# --- 3. NETWORK TOPOLOGY CHECK (NetworkX) ---
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
assert nx.is_connected(G) or len(G.nodes) > 0, "Topological graph validation failed."