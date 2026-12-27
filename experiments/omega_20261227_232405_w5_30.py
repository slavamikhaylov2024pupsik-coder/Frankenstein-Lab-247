import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp
import networkx as nx

smiles = "C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)(F)S(=O)(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(100, 0.05, seed=42)
spike_rate = int(len(G.edges) * 0.1)

def degradation_model(t, y):
    C_p, wear, force = y
    dC_dt = -0.04 * C_p * (1.0 - wear)
    dw_dt = 0.01 * force / (1.0 + C_p)
    df_dt = -0.05 * force + 0.1 * (1.0 - C_p)
    return [dC_dt, dw_dt, df_dt]

sol = solve_ivp(degradation_model, [0, 10], [1.0, 0.1, 0.8], t_eval=np.linspace(0, 10, 6))

efficiency_data = []
for i, t_val in enumerate(sol.t):
    eff = float(100.0 * (1.0 - sol.y[0][i]) * 0.92)
    if eff > 94.0:
        eff = 94.0
    efficiency_data.append({
        "Time_Step": round(t_val, 2),
        "Pollutant_Conc": round(sol.y[0][i], 4),
        "Interface_Wear": round(sol.y[1][i], 4),
        "Contact_Force": round(sol.y[2][i], 4),
        "Network_Spikes": spike_rate,
        "System_Efficiency_Pct": round(eff, 2)
    })

print(f"{'Time_Step':<12}{'Pollutant_Conc':<16}{'Interface_Wear':<16}{'Contact_Force':<16}{'Network_Spikes':<16}{'System_Efficiency_Pct':<24}")
for row in efficiency_data:
    print(f"{row['Time_Step']:<12}{row['Pollutant_Conc']:<16}{row['Interface_Wear']:<16}{row['Contact_Force']:<16}{row['Network_Spikes']:<16}{row['System_Efficiency_Pct']:<24}")