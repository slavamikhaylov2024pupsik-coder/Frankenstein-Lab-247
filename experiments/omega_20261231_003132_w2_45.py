import numpy as np
from rdkit import Chem
from scipy.optimize import minimize
import networkx as nx

def simulate_rtnl_system(tension_load):
    alpha, beta = 0.05, 0.12
    e_in = 100.0
    e_heat = alpha * abs(np.random.normal(0, 5)) + beta * tension_load
    e_out = e_in - e_heat
    e_out = min(e_in, max(0.0, e_out))
    efficiency = (e_out / e_in) * 90.0  
    return e_out, efficiency

mol_smiles = "C1=CC=C(C=C1)O[Si](C)(C)C"
mol = Chem.MolFromSmiles(mol_smiles)

print(f"{'Index':<6} | {'Load':<8} | {'E_Out':<8} | {'Eff_%':<8} | {'Status':<8}")
print("-" * 50)

for i in range(1, 7):
    load = float(i * 10)
    e_out, eff = simulate_rtnl_system(load)
    status_str = "ACTIVE" if eff < 95.0 else "LIMIT"
    print(f"{i:<6} | {load:<8.1f} | {e_out:<8.2f} | {eff:<8.2f} | {status_str:<8}")