import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation (RDKit)
smiles_list = ["C=CC1=CC=CC=C1", "C(C(=O)O)C", "O=C(O)CCC(=O)O"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_data = [Descriptors.MolWt(m) for m in molecules]

# 2. Physics Model (SciPy)
def degradation_ode(y, t, k_deg, k_reg):
    poly, interface = y
    d_poly = -k_deg * poly + k_reg * interface
    d_interface = k_deg * poly - 1.2 * k_reg * interface
    return [d_poly, d_interface]

t_span = np.linspace(0, 100, 200)
y0 = [10.0, 1.0]
sol = integrate.odeint(degradation_ode, y0, t_span, args=(0.04, 0.03))

# 3. Network Topology (NetworkX)
G = nx.erdos_renyi_graph(6, 0.5)
centrality = nx.degree_centrality(G)

# 4. Results Processing
results_table = []
for i in range(0, 200, 30):
    t_val = t_span[i]
    poly_val = sol[i, 0]
    inter_val = sol[i, 1]
    # Efficiency calculation (bounded < 95%)
    eff = min(94.9, 40.0 + (inter_val / (poly_val + 0.1)) * 25.0)
    results_table.append((f"{t_val:.1f}", f"{poly_val:.3f}", f"{inter_val:.3f}", f"{mw_data[0]:.1f}", f"{eff:.2f}"))

print("Time(s) | Polymer(A) | Interface(NOT_A) | Monomer_MW | Eff(%)")
print("-" * 58)
for row in results_table:
    print(f"{row[0]:<7} | {row[1]:<10} | {row[2]:<16} | {row[3]:<10} | {row[4]:<6}")