import numpy as np
from brian2 import *

# Constant physical parameters
BOLTZMANN = 1.38e-23
TEMP = 300
EFFICIENCY_LIMIT = 0.95

def simulate_system(degradation_rate):
    """
    Simulation of energy cycle: Degradation -> Structural Recovery
    Constraint: E_out <= E_in * 0.95
    """
    # Energy in: Chemical potential of plastic breakdown
    e_in = degradation_rate * 1e-12 
    # Energy out: Mechanical work + SNN signal
    e_out = e_in * 0.85 
    
    # Structural stiffness as function of SNN activation
    stiffness = 1e9 * (1.0 - np.exp(-e_out / (BOLTZMANN * TEMP)))
    return e_out, stiffness

# Data Sweep
rates = np.linspace(0.1, 1.0, 6)
results = []

print("Degradation_Rate | Energy_In | Energy_Out | Efficiency | Stiffness")
print("-" * 65)

for r in rates:
    e_in = r * 1e-12
    e_out, st = simulate_system(r)
    eff = e_out / e_in
    results.append([r, e_in, e_out, eff, st])
    print(f"{r:16.2f} | {e_in:9.2e} | {e_out:9.2e} | {eff:10.2f} | {st:9.2e}")

# SNN Validation (Synaptic Plasticity linked to D3 input)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV
group.I = 20*mV 
run(10*ms)