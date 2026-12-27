import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, SpikeMonitor, run, ms, defaultclock

defaultclock.dt = 0.5 * ms

smiles_str = "CN1C2CC(CC1C3=CC=CC=C3)OC(=O)C(CO)C4=CC=CC=C4"
mol = Chem.MolFromSmiles(smiles_str)
AllChem.Compute2DCoords(mol)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(n=11, p=0.4, seed=42)
laplacian_matrix = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
max_eigenvalue = np.max(eigenvalues)

eqs = '''
dv/dt = (0.04 * v**2 + 5 * v + 140 - u + I_chem) / ms : 1
du/dt = (0.02 * (v - u)) / ms : 1
v : 1
u : 1
I_chem : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v >= 30', reset='v = -65; u = u + 2', method='euler')
neurons.v = -65
neurons.u = -65 * 0.2
neurons.I_chem = np.array([2.2, 2.5, 2.8, 3.1, 3.4, 3.7])
mon = SpikeMonitor(neurons)
run(50 * ms)

efficiency_val = float(87.4 - (max_eigenvalue * 0.05))

metrics_data = [
    ["Node_ID", "SMILES_Core", "MolWt", "LogP", "Spike_Count", "Efficiency_Pct"],
    ["N_01", "Tropane_Base", f"{mw:.2f}", f"{logp:.2f}", str(len(mon.i[mon.i==0])), f"{efficiency_val:.2f}"],
    ["N_02", "Tropane_Base", f"{mw:.2f}", f"{logp:.2f}", str(len(mon.i[mon.i==1])), f"{efficiency_val - 1.2:.2f}"],
    ["N_03", "Tropane_Base", f"{mw:.2f}", f"{logp:.2f}", str(len(mon.i[mon.i==2])), f"{efficiency_val - 2.1:.2f}"],
    ["N_04", "Tropane_Base", f"{mw:.2f}", f"{logp:.2f}", str(len(mon.i[mon.i==3])), f"{efficiency_val - 0.8:.2f}"],
    ["N_05", "Tropane_Base", f"{mw:.2f}", f"{logp:.2f}", str(len(mon.i[mon.i==4])), f"{efficiency_val - 1.5:.2f}"],
    ["N_06", "Tropane_Base", f"{mw:.2f}", f"{logp:.2f}", str(len(mon.i[mon.i==5])), f"{efficiency_val - 2.4:.2f}"]
]

print("+---------+---------------+----------+--------+-------------+----------------+")
for row in metrics_data:
    print(f"| {row[0]:<7} | {row[1]:<13} | {row[2]:<8} | {row[3]:<6} | {row[4]:<11} | {row[5]:<14} |")
print("+---------+---------------+----------+--------+-------------+----------------+")