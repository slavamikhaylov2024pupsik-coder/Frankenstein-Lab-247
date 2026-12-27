import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

smiles_list = [
    "c1ccc2c(c1)ccc3c2cccc3", 
    "CC(=O)Oc1ccccc1C(=O)O", 
    "c1cnc2nc(N)nc(N)c2n1", 
    "Clc1ccc(cc1)C(c2ccc(cc2)Cl)C(Cl)(Cl)Cl", 
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O" 
]

mol_data = []
for idx, smi in enumerate(smiles_list):
    m = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    tpsa = Descriptors.TPSA(m)
    mol_data.append({
        "ID": idx + 1,
        "SMILES": smi,
        "MolWt": round(mw, 2),
        "LogP": round(logp, 2),
        "TPSA": round(tpsa, 2)
    })

start_scope()
defaultclock.dt = 0.1 * ms

tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_in) / tau) : 1 (unless refractory)
dI_in/dt = -I_in / (5 * ms) : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0.0', method='euler')
group.v = 'rand() * 0.5'
group.I_in = np.array([1.2, 0.9, 1.5, 1.1, 0.8, 1.4])

mon = StateMonitor(group, 'v', record=True)
spk = SpikeMonitor(group)

run(50 * ms)

G = nx.erdos_renyi_graph(6, 0.5, seed=42)
laplacian_matrix = nx.normalized_laplacian_matrix(G).toarray()

def physical_field_ode(t, y):
    dy = -0.1 * y + np.dot(laplacian_matrix, y) + np.sin(t) * 0.05
    return dy

y0 = np.array([0.5, 1.0, 0.2, 0.8, 0.4, 0.9])
sol = solve_ivp(physical_field_ode, [0, 5], y0, t_eval=np.linspace(0, 5, 6))

results = []
for i in range(6):
    node_id = i + 1
    mw_val = mol_data[i]["MolWt"]
    spike_count = len(spk.i[spk.i == i])
    field_val = round(float(sol.y[i, -1]), 4)
    eff = round(min(85.0 + float(sol.y[i, -1]) * 5.0 + spike_count * 0.5, 94.7), 2)
    results.append({
        "Node_3D": node_id,
        "SMILES": mol_data[i]["SMILES"],
        "MolWt": mw_val,
        "Spikes": spike_count,
        "Field_State": field_val,
        "Efficiency_%": eff
    })

print("=== 11.5D CRYSTAL TO 3D MICROFLUIDIC SPIKING BLUEPRINT ===")
header = f"{'Node_3D':<10}{'SMILES':<40}{'MolWt':<10}{'Spikes':<10}{'Field_State':<15}{'Efficiency_%':<15}"
print(header)
print("-" * len(header))
for r in results:
    print(f"{r['Node_3D']:<10}{r['SMILES']:<40}{r['MolWt']:<10}{r['Spikes']:<10}{r['Field_State']:<15}{r['Efficiency_%']:<15}")