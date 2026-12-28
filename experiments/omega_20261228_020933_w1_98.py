import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

np.random.seed(42)
num_nodes = 6

G = nx.erdos_renyi_graph(n=num_nodes, p=0.6, seed=42)

smiles_list = [
    "C1=CC=CC=C1", 
    "CC(=O)OC1=CC=CC=C1C(=O)O", 
    "C1CCCCC1", 
    "CN1C=NC2=C1C(=N[C@@H](C2=O)N)", 
    "C(#N)C(#N)", 
    "C1=CC=C(C=C1)C=CC2=CC=CC=C2" 
]

mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw = [Descriptors.MolWt(m) for m in mols]
logp = [Descriptors.MolLogP(m) for m in mols]

def neuron_model(v, t):
    return -v + np.sin(t)

t_eval = np.linspace(0, 10, 10)
firing_rates = []
for i in range(num_nodes):
    v0 = np.random.uniform(0, 15)
    sol = odeint(neuron_model, v0, t_eval)
    fr = float(np.mean(np.abs(sol)) * 5.0)
    firing_rates.append(fr)

header = f"{'Node_ID':<15} | {'Mol_Weight':<12} | {'Impedance_Ohm':<15} | {'Firing_Rate_Hz':<15} | {'Efficiency_Pct':<15}"
separator = "-" * len(header)
print("=== ТАБЛИЦА ПАРАМЕТРОВ УГЛЕРОДНО-НАНОТРУБНОГО ТАКТИЛЬНОГО УЗЛА (CNT-NTN) ===")
print(header)
print(separator)

for i in range(num_nodes):
    node_id = f"CNT_Node_{i}"
    mol_weight = mw[i]
    log_p = logp[i]
    firing_rate = firing_rates[i]
    sys_efficiency = float(np.clip(70.0 + (log_p * 2.3) - (mol_weight * 0.05), 45.0, 94.5))
    impedance_ohm = float(150.0 + mol_weight * 0.8)
    
    row = f"{node_id:<15} | {mol_weight:<12.2f} | {impedance_ohm:<15.2f} | {firing_rate:<15.2f} | {sys_efficiency:<15.2f}"
    print(row)