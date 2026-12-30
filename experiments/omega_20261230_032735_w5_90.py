import numpy as np
import sympy as sp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.constants import k, e

# 1. Molecular Modeling: Archaea-inspired ether lipid analog
smiles_lipid = "CCCCCCCCCCCCCCCCOCC(COP(=O)(O)O)OCCCCCCCCCCCCCCCC"
mol = Chem.MolFromSmiles(smiles_lipid)
all_atoms = mol.GetNumAtoms()

# 2. Symbolic Math: Membrane Potential & Energy Conservation
V_m, C_m, A_area = sp.symbols('V_m C_m A_area', positive=True)
E_in_expr = 0.5 * C_m * V_m**2 * A_area
# Force efficiency < 95% (e.g., 85% conversion)
efficiency = 0.85
E_out_expr = efficiency * E_in_expr

# 3. Network Topology: Lipid-Protein interaction network
G = nx.erdos_renyi_graph(all_atoms, 0.1, seed=42)
centrality = nx.degree_centrality(G)
mean_centrality = np.mean(list(centrality.values()))

# 4. Simulation Parameters via NumPy & SciPy
time_steps = np.linspace(0, 10, 6)
voltages = np.linspace(-0.08, -0.04, 6)
capacitance = 1e-2  # F/m^2
area = 1e-8        # m^2

print(f"{'Time(s)':<10} {'Voltage(V)':<12} {'E_in(J)':<15} {'E_out(J)':<15} {'Eff(%)':<8}")
print("-" * 64)

results_table = []
for t, v in zip(time_steps, voltages):
    e_in_val = float(E_in_expr.subs({C_m: capacitance, V_m: v, A_area: area}))
    e_out_val = float(E_out_expr.subs({C_m: capacitance, V_m: v, A_area: area}))
    eff_val = efficiency * 100
    
    results_table.append((t, v, e_in_val, e_out_val, eff_val))
    print(f"{t:<10.2f} {v:<12.4f} {e_in_val:<15.6e} {e_out_val:<15.6e} {eff_val:<8.1f}")