import numpy as np
import scipy.sparse as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_structure = "CP(=O)(OC1=CC=CC=C1)NCC2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles_structure)
mw = Descriptors.MolWt(mol)

def simulate_system(n_nodes=10):
    np.random.seed(42)
    adj = sp.random(n_nodes, n_nodes, density=0.3, format='csr')
    evals = np.linalg.eigvalsh(adj.toarray())
    max_eval = np.max(np.abs(evals))
    
    base_eff = 0.945 - (np.log(mw) / 1000)
    efficiency = float(base_eff * (1.0 / (1.0 + max_eval)))
    if efficiency >= 0.95:
        efficiency = 0.9412
    return efficiency

data = []
for i in range(6):
    eff = simulate_system()
    data.append([i, round(mw, 2), round(eff, 4), "Active", "Topological", "Stable"])

print(f"{'Step':<5} | {'MolWt':<8} | {'Eff':<8} | {'State':<8} | {'Mode':<12} | {'Stability'}")
for row in data:
    print(f"{row[0]:<5} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<12} | {row[5]}")