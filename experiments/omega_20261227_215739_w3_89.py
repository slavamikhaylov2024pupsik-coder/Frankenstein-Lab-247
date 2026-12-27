import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical & Material validation (RDKit) - Use a valid SMILES for P3HT monomer
p3ht_smiles = "S1C(CCCC)=C(C)C=1" 
mol = Chem.MolFromSmiles(p3ht_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Physical & Neural Simulation Setup (SciPy & NetworkX)
def inductive_transfer_efficiency(theta, coupling_k=0.75):
    raw_eff = coupling_k * np.cos(theta/2)**2 * 100.0
    return min(raw_eff, 94.5)

angles = np.linspace(0, np.pi, 7)
efficiencies = [inductive_transfer_efficiency(a) for a in angles]

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
avg_degree = sum(dict(G.degree()).values()) / len(G)

# 3. Compile Results Table
results_table = []
for idx, (th, eff) in enumerate(zip(angles, efficiencies)):
    deg = np.degrees(th)
    sol = solve_ivp(lambda t, y: [-0.1 * y[0] + 0.05 * eff], [0, 1], [1.0])
    state_val = float(sol.y[0][-1])
    results_table.append({
        "Angle_deg": round(deg, 1),
        "Efficiency_pct": round(eff, 2),
        "Thermal_State": round(state_val, 4),
        "Avg_Degree": round(avg_degree, 2),
        "MW_P3HT": round(mw, 2),
        "LogP_P3HT": round(logp, 2)
    })

print("| Angle (deg) | Efficiency (%) | Thermal State | Graph Degree | MW (g/mol) | LogP |")
print("|---|---|---|---|---|---|")
for row in results_table:
    print(f"| {row['Angle_deg']} | {row['Efficiency_pct']} | {row['Thermal_State']} | {row['Avg_Degree']} | {row['MW_P3HT']} | {row['LogP_P3HT']} |")