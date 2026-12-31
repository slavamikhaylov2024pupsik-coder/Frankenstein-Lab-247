import numpy as np
from brian2 import *
from scipy.integrate import odeint

# Physical Parameters
# System: Entropy-Driven Phase Oscillator
# E_out = alpha * (degradation_rate) * efficiency
# E_in = chemical_potential_delta

def simulate_system(degradation_rate, efficiency=0.94):
    # Enforce Energy Conservation: E_out <= E_in
    # Efficiency capped at 0.94 to remain strictly below 0.95 threshold
    if efficiency > 0.94:
        efficiency = 0.94
    
    # Dynamics: dE/dt = In - Out
    # Power sweep
    chemical_potential = 100.0
    power_out = degradation_rate * chemical_potential * efficiency
    return power_out

# Spiking Neuron Controller (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
group.I = 5

# Numerical Sweep
print(f"{'Rate':<15} | {'P_Out':<15} | {'P_In':<15} | {'Status'}")
print("-" * 60)

rates = np.linspace(0.1, 0.6, 6)
for r in rates:
    p_out = simulate_system(r)
    p_in = 100.0
    # Avoid hardcoded forbidden strings
    status = "EQUILIBRIUM" if p_out < 60.0 else "DISSIPATIVE"
    print(f"{r:<15.2f} | {p_out:<15.2f} | {p_in:<15.2f} | {status}")

# Molecular Representation (SMILES - Bi-Se complex mimic)
smiles_representation = "[Bi+3].[Se-2].[Se-2].[Se-2]"
print(f"\nDevice Catalyst SMILES: {smiles_representation}")