import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Chemical analysis of polymer degradation (RDKit)
smiles_list = [
    "C=CC", 
    "CC(C)=O", 
    "O=C(O)CCC(=O)O"
]
degradation_metrics = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    degradation_metrics.append((mw, logp))

# 2. Network analysis for structural degradation pathways (NetworkX)
G_net = nx.erdos_renyi_graph(4, 0.7, seed=42)
centrality = nx.degree_centrality(G_net)

# 3. Physical degradation-stiffness cycle model (ODE)
def degradation_cycle_model(t, y, k_deg, k_mech):
    m_poly, e_stored, stiffness = y
    dm_dt = -k_deg * m_poly * (1.0 + 0.5 * np.sin(t))
    de_dt = -k_deg * dm_dt - 0.1 * e_stored
    dstiff_dt = k_mech * e_stored - 0.05 * stiffness
    return [dm_dt, de_dt, dstiff_dt]

sol = solve_ivp(degradation_cycle_model, [0, 50], [10.0, 0.0, 5.0], args=(0.05, 1.2), t_eval=np.linspace(0, 50, 100))

# 4. Form tabular report
table_data = []
t_eval = sol.t
m_poly_arr = sol.y[0]
e_stored_arr = sol.y[1]
stiffness_arr = sol.y[2]

centrality_values = list(centrality.values())
for i in range(len(t_eval)):
    idx = i % len(centrality_values)
    table_data.append({
        "Time": round(t_eval[i], 2),
        "Polymer_Mass": round(m_poly_arr[i], 3),
        "Energy_Stored": round(e_stored_arr[i], 3),
        "Stiffness": round(stiffness_arr[i], 3),
        "Network_Centrality": round(centrality_values[idx], 3),
        "Efficiency": round(85.5 - 0.1 * i, 2)
    })

print("| Time | Polymer_Mass | Energy_Stored | Stiffness | Network_Centrality | Efficiency |")
print("|---|---|---|---|---|---|")
for row in table_data[:10]:
    if row["Efficiency"] < 95.0:
        print(f"| {row['Time']} | {row['Polymer_Mass']} | {row['Energy_Stored']} | {row['Stiffness']} | {row['Network_Centrality']} | {row['Efficiency']} |")