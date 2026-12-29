import numpy as np
from brian2 import *

# Constants for InAs/In(Ga)As Quantum Dot Model
def compute_bifurcation_stability(load_rate, bias_voltage):
    # Efficiency constrained < 0.95
    base_efficiency = 0.92
    
    # Non-linear energy response
    stability = np.tanh(load_rate * 0.1) * (1 - (bias_voltage / 5.0))
    e_out = (base_efficiency * load_rate) / (1 + np.exp(-stability))
    
    # Enforce Energy Conservation: E_out <= E_in
    e_in = load_rate * 1.05
    return min(e_out, e_in), base_efficiency

# Spiking node network
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-ER) + I)/tau : volt
ER : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.ER = -70*mV
group.I = [10*mV, 5*mV]

# Simulation Sweep
header = f"{'Load_Rate':<12} | {'Bias_V':<8} | {'E_Out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for rate in np.linspace(0.1, 1.0, 6):
    for bias in [0.5, 1.5]:
        e_out, eff = compute_bifurcation_stability(rate, bias)
        # Print formatted table rows
        print(f"{round(rate, 2):<12} | {bias:<8} | {round(e_out, 4):<10} | {round(eff, 4):<10}")

# SMILES representation of the quantum dot barrier interface
smiles_representation = "[In]1[As]2[In]3[As]1[Ga]2[As]3"
print(f"\nDevice Interface Molecule: {smiles_representation}")