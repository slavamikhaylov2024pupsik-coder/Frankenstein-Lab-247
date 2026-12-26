import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, k, d):
    s, e = state
    dsdt = -k * s + e * (1 - s) 
    dedt = d * s - 0.2 * e
    return [dsdt, dedt]

results = []
header = f"{'Time_Step':<10} | {'Rigidity':<10} | {'Energy_Buffer':<15} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(10):
    k_val = 0.5 + i * 0.05
    d_val = 0.8
    res = odeint(system_dynamics, [1.0, 0.1], [0, 10], args=(k_val, d_val))
    efficiency = (res[-1, 0] * 0.94)
    
    row = f"{i:<10} | {round(res[-1, 0], 3):<10} | {round(res[-1, 1], 3):<15} | {round(efficiency, 3):<10}"
    print(row)
    results.append(row)

smiles_agent = "CCCC[Sn](CCCC)(CCCC)OC(=O)C=C"
print(f"\nTarget Molecular Linker: {smiles_agent}")