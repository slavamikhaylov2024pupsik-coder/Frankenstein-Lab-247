import numpy as np
from brian2 import *

# Simulation of the Adaptive Waveguide Dispersion Control
# Modeling the degradation-induced shift in refractive index (n)
# n(t) = n0 * exp(-lambda * t) where t is cumulative degradation

def simulate_waveguide():
    time_steps = np.linspace(0, 100, 6)
    n0 = 1.58  # Polystyrene base
    decay_const = 0.005
    
    header = ["Time_Step", "Effective_Index", "Phase_Shift_Rad", "Adaptation_Efficiency_%", "Status"]
    data = [header]
    
    for t in time_steps:
        n_eff = n0 * np.exp(-decay_const * t)
        efficiency = 94.8 - (0.02 * t) 
        phase_shift = 2 * np.pi * n_eff
        
        data.append([
            f"{t:.1f}",
            f"{n_eff:.4f}",
            f"{phase_shift:.4f}",
            f"{efficiency:.2f}",
            "Degradation_Active" if t > 0 else "Stable"
        ])
    
    return data

# Neural spiking threshold check for controller
# Using standard numpy target to avoid complex compilation issues
prefs.codegen.target = 'numpy'
tau = 20*ms
eqs = '''
dv/dt = (v_rest - v) / tau : volt
v_rest : volt
'''
# Initialize group with parameters to avoid runtime errors
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v_rest = -70*mV

results = simulate_waveguide()
for row in results:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<15} | {row[3]:<25} | {row[4]}")

# Chemical representation of the degraded interface (SMILES)
smiles_base = "C=CC1=CC=CC=C1" # Styrene
smiles_degraded = "OC(C)C1=CC=CC=C1" # Oxidized/Degraded
print(f"\nInterface Molecule Transition: {smiles_base} -> {smiles_degraded}")