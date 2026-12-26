import numpy as np
from rdkit import Chem

# Chemical model: Algal-EPS functionalized surface for heavy metal binding
smiles_eps = "C(C1C(C(C(C(O1)O)O)O)C(=O)O)O"
mol = Chem.MolFromSmiles(smiles_eps)

def calculate_bionode_efficiency(n_nodes, sensor_drift):
    base_efficiency = 0.94
    loss = (sensor_drift * 0.12) + (1.0 / n_nodes)
    return round(base_efficiency - loss, 4)

data = []
headers = ["Node_ID", "Drift_Factor", "Spike_Freq_Hz", "Power_pJ", "Detection_Eff"]
for i in range(1, 7):
    drift = 0.01 * i
    eff = calculate_bionode_efficiency(100 * i, drift)
    data.append([i, drift, 25.5 + i, 42.0 + (i * 1.5), eff])

print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<15} {headers[3]:<12} {headers[4]:<15}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<15.2f} {row[2]:<15.1f} {row[3]:<12.1f} {row[4]:<15.4f}")

print("\n[PHYSICS_FORMULA]: dV/dt = (I_ext - sum(g_i * (V - E_i))) / C_m")