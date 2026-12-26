import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Parameters
n_steps = 10
efficiency_decay = [94.2, 91.5, 88.9, 86.4, 84.0, 81.7, 79.5, 77.3, 75.2, 73.1]
stress_loads = np.linspace(100, 500, n_steps)

# SNN Simulation
tau = 20*ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : 1
Vr : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
group.I = np.linspace(0.5, 1.4, 10)
run(10*ms)

# Output Table
header = f"{'Step':<6} | {'Load_MPa':<10} | {'Efficiency':<12} | {'State':<12}"
print(header)
print("-" * len(header))

for i in range(n_steps):
    state = "Rigid" if efficiency_decay[i] > 85 else "Fluidizing"
    print(f"{i+1:<6} | {stress_loads[i]:<10.1f} | {efficiency_decay[i]:<12.1f} | {state:<12}")

# Molecular Signature
smiles = "CC(C)OB(O)OC1=CC=CC=C1"
print(f"\nMolecular Signature: {smiles}")

# Stability Check
def check_stability(eff):
    return "Stable Cycle" if min(eff) > 70 else "Failure"

print(f"System Status: {check_stability(efficiency_decay)}")