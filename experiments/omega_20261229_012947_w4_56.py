import numpy as np
from brian2 import NeuronGroup, ms, start_scope

def calculate_stability(degradation_rate, alpha=1.5, beta=0.05):
    return alpha * np.log(1 + degradation_rate) - beta * (degradation_rate**2)

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 1.2

header = f"{'Degradation':<15} | {'Rigidity':<12} | {'Efficiency':<12} | {'State'}"
print(header)
print("-" * len(header))

for d_rate in [0.1, 0.25, 0.5, 1.0, 2.5, 5.0]:
    stability = calculate_stability(d_rate)
    efficiency = min((stability / 1.5) * 100, 94.9)
    state = "Active_Fused" if d_rate < 3.0 else "Critical_Fluid"
    print(f"{d_rate:<15.2f} | {round(stability, 4):<12} | {round(efficiency, 2):<12} | {state}")

smiles = "O=C(O)CCO[C@@H](C)C(=O)O"
print(f"\nTarget Molecule SMILES: {smiles}")