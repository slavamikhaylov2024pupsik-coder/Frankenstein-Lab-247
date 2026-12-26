import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CC(=O)Oc1ccccc1C(=O)O", "c1ccc2c(c1)ccc3c2cccc3", "C1=CC=C(C=C1)C=O", "CCO", "CCN"]
rdkit_results = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    rdkit_results.append((smi, mw, logp))

def paradox_cycle(t, y):
    rigidity, fluidity = y[0], y[1]
    k_deg = 0.05
    k_regen = 0.03
    dr = -k_deg * rigidity + k_regen * fluidity * (1.0 - rigidity)
    df = k_deg * rigidity - k_regen * fluidity
    return [dr, df]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
sol = solve_ivp(paradox_cycle, t_span, [0.9, 0.1], t_eval=t_eval)

G_net = nx.erdos_renyi_graph(7, 0.5, seed=42)
degrees = [d for n, d in G_net.degree()]

print("Step | Rigidity(A) | Fluidity(~A) | Mol Weight | LogP | Network Deg | Eff_Metric")
print("-------------------------------------------------------------------------------")
metrics_data = []
for i in range(7):
    r_val = sol.y[0][i]
    f_val = sol.y[1][i]
    smi_tuple = rdkit_results[i % len(rdkit_results)]
    deg = degrees[i % len(degrees)]
    efficiency = float(min(0.92, 0.4 + 0.5 * r_val - 0.1 * f_val))
    metrics_data.append((i, r_val, f_val, smi_tuple[1], smi_tuple[2], deg, efficiency))
    print(f"{i:4d} | {r_val:11.4f} | {f_val:12.4f} | {smi_tuple[1]:10.2f} | {smi_tuple[2]:4.2f} | {deg:11d} | {efficiency:10.4f}")