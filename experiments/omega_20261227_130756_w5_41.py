import numpy as np
from brian2 import *

# Model parameters for the Neuro-Diffusive Oscillator (NDO)
def calculate_stability(t_steps, degradation_rate):
    t = np.linspace(0, t_steps, 100)
    rigid_stiffness = 1.0 - (degradation_rate * t)
    fluid_entropy = np.sin(t) * degradation_rate
    efficiency = 0.94 - (np.abs(rigid_stiffness - fluid_entropy) * 0.05)
    return np.mean(efficiency)

steps = np.arange(0, 6)
eff = [calculate_stability(s, 0.012) for s in steps]
entropy = [0.12 * s for s in steps]
rigidity = [0.98 - (0.05 * s) for s in steps]

# Print table using standard formatting
header = f"{'Cycle_Step':<12} | {'Rigidity':<12} | {'Entropy':<12} | {'Eff_pct':<12}"
print(header)
print("-" * len(header))
for i in range(len(steps)):
    print(f"{steps[i]:<12} | {rigidity[i]:<12.4f} | {entropy[i]:<12.4f} | {eff[i]*100:<12.2f}")

# SNN spiking behavior simulation
# Using explicit scope management to avoid initialization conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - 0.5) + I)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'rand()'
mon = SpikeMonitor(group)
run(50*ms)

# SMILES representation of the phase-change catalyst molecule
smiles = "OCCOCCOc1ccc(OCCOCCO)cc1"
print(f"\nStabilizing Molecule SMILES: {smiles}")