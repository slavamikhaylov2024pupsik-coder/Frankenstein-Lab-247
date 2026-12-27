import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

b2.prefs.codegen.target = 'numpy'
b2.seed(42)

smiles_list = [
    "CC(C)(C)C1=CC(=C(C(=C1)O)C(C)(C)C)CC2=CC(=C(C(=C2)O)C(C)(C)C)C",
    "C1=CC=C(C=C1)O",
    "CC(=O)OC1=CC=CC=C1C(=O)O"
]

molecular_metrics = [(Descriptors.MolWt(Chem.MolFromSmiles(s)), Descriptors.MolLogP(Chem.MolFromSmiles(s))) for s in smiles_list]

eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = b2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = 'i * 0.1'
mon = b2.StateMonitor(group, 'v', record=True)
b2.run(50 * b2.ms)

G = nx.erdos_renyi_graph(16, 0.3, seed=42)
eigenvalues = np.linalg.eigvalsh(nx.normalized_laplacian_matrix(G).toarray())

efficiency_data = []
for step in range(6):
    base_eff = 92.5 - (step * 2.1) + (np.sin(step) * 1.5)
    constrained_eff = max(65.0, min(94.9, base_eff))
    mean_voltage = np.mean(mon.v[:, -1])
    current_flow = const.elementary_charge * 1e19 * (step + 1)
    
    efficiency_data.append({
        "Step": step + 1,
        "Efficiency (%)": round(constrained_eff, 2),
        "Mem_Voltage (V)": round(float(mean_voltage), 4),
        "Current_nA": round(float(current_flow), 2),
        "Eigen_Val": round(float(eigenvalues[step % len(eigenvalues)]), 4),
        "MW_Polymer": round(float(molecular_metrics[step % len(molecular_metrics)][0]), 2)
    })

print(f"{'Step':<5} | {'Eff (%)':<8} | {'Voltage':<8} | {'Current':<8} | {'Eigen':<8} | {'MW'}")
print("-" * 65)
for row in efficiency_data:
    print(f"{row['Step']:<5} | {row['Efficiency (%)']:<8} | {row['Mem_Voltage (V)']:<8} | {row['Current_nA']:<8} | {row['Eigen_Val']:<8} | {row['MW_Polymer']}")