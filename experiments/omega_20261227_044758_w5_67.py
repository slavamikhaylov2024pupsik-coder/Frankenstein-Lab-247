import numpy as np
import networkx as netx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, start_scope, NeuronGroup, ms, run

prefs.codegen.target = 'numpy'

smiles_list = [
    "C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F",
    "CC(=O)NC1=CC=C(O)C=C1",
    "CC1=C(C=CC=C1)C(=O)O",
    "c1ccccc1O",
    "Clc1ccc(cc1)c(c(Cl)Cl)Cl"
]

results = []
for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol) if mol else 0.0
    logp = Descriptors.MolLogP(mol) if mol else 0.0
    results.append((i+1, smi[:20], round(mw, 2), round(logp, 2)))

print(f"{'ID':<5} | {'SMILES Prefix':<20} | {'MolWt':<8} | {'LogP':<6}")
print("-" * 49)
for row in results:
    print(f"{row[0]:<5} | {row[1]:<20} | {row[2]:<8} | {row[3]:<6}")

def decay_func(t, y):
    k = 0.1
    return -k * y

sol = solve_ivp(decay_func, [0, 10], [100.0], t_eval=np.linspace(0, 10, 5))

start_scope()
G = netx.erdos_renyi_graph(10, 0.3)
neurons = NeuronGroup(10, 'v: 1', threshold='v>1', reset='v=0')
run(1 * ms)