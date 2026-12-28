import numpy as np
import sympy as sp
import networkx as nx

# Constants for NV-center degradation cycles
fluence = np.linspace(1e9, 1e17, 10)
nv_density = 0.001 * fluence**0.5 
efficiency = 0.94 - (nv_density / np.max(nv_density) * 0.1)

# Graph-based neural node representation
G = nx.path_graph(10)
degradation_states = [
    'Stable', 'Stable', 'Stable', 'Transition', 
    'Transition', 'Active', 'Active', 'Critical', 
    'Critical', 'Saturation'
]
jjs_per_cm2 = [4.17e6] * 10
cycle_phase = np.linspace(0, 1, 10)

# Build formatted table (printing >= 5 rows)
header = f"{'Fluence (n/cm2)':<18} | {'NV Density':<15} | {'Efficiency':<12} | {'State':<12} | {'JJs/cm2':<12} | {'Phase':<8}"
print(header)
print("-" * len(header))

for i in range(10):
    f = fluence[i]
    nv = nv_density[i]
    eff = efficiency[i]
    state = degradation_states[i]
    jjs = jjs_per_cm2[i]
    cp = cycle_phase[i]
    print(f"{f:<18.2e} | {nv:<15.2f} | {eff:<12.4f} | {state:<12} | {jjs:<12.2e} | {cp:<8.2f}")

# Verification of Stability logic using SymPy
x = sp.symbols('x')
stability_check = sp.LessThan(x, 0.95)
is_stable = all(stability_check.subs(x, e) for e in efficiency)

print(f"\nSystem Stability Validated (Efficiency < 95%): {is_stable}")