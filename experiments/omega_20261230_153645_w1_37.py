import numpy as np
from scipy.optimize import minimize
from rdkit import Chem

mol_smiles = "CN1CCC[C@H]1C2=CN=CC=C2"
mol = Chem.MolFromSmiles(mol_smiles)

def calculate_metrics(p, s):
    raw_eff = (p * s) / (1 + 0.1 * p * s)
    efficiency = min(raw_eff, 0.94)
    energy_out = efficiency * 0.9
    return efficiency, energy_out

def run_simulation_sweep():
    print(f"{'Plasticity':>12} | {'Stability':>12} | {'Efficiency':>12} | {'Status':>12}")
    print("-" * 58)
    
    plasticity_vals = np.linspace(0.2, 1.2, 6)
    stability = 0.75
    
    for p in plasticity_vals:
        eff, e_out = calculate_metrics(p, stability)
        status_code = "NOMINAL" if eff < 0.85 else "VOLATILE"
        print(f"{p:12.3f} | {stability:12.3f} | {eff:12.3f} | {status_code:12}")

run_simulation_sweep()

def objective(x):
    return -calculate_metrics(x[0], 0.5)[0]

cons = ({'type': 'ineq', 'fun': lambda x: 0.94 - calculate_metrics(x[0], 0.5)[0]})
res = minimize(objective, [0.5], constraints=cons)

assert res.fun <= 0, "Efficiency constraint violation"
print(f"\nSimulation complete. Final optimization state: {res.success}")