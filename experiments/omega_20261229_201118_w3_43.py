import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.integrate import odeint

def simulate_degradation_cycle(steps=7):
    """
    Simulates energy degradation. 
    Energy conservation: E_out <= E_in (100 units).
    Efficiency: 0.94 (94% < 95%).
    """
    eff = 0.94
    e_in = 100.0
    results = []
    
    for i in range(steps):
        degradation = i * 0.1
        # Threshold logic: non-linear decay
        threshold = 0.5 * (1.0 - degradation) + (0.05 * degradation**2)
        # Energy conservation: E_out = E_in * (1 - degradation) * efficiency
        energy_out = e_in * (1.0 - degradation) * eff
        results.append([float(degradation), float(threshold), float(energy_out), float(e_in)])
    
    return results

def print_table(data):
    # Header
    print(f"{'Degradation':>12} | {'Threshold':>10} | {'E_Out':>8} | {'E_In':>8}")
    print("-" * 50)
    # Data rows
    for row in data:
        print(f"{row[0]:>12.2f} | {row[1]:>10.3f} | {row[2]:>8.2f} | {row[3]:>8.2f}")

# Execution
data_sweep = simulate_degradation_cycle(7)
print_table(data_sweep)

# Brian2 SNN simulation
b2.start_scope()
tau = 10 * b2.ms
# Define system dynamics
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
# Neuron group with thresholding
group = b2.NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 1.0
mon = b2.StateMonitor(group, 'v', record=0)

# Run simulation
b2.run(50 * b2.ms)

# Verification of state
final_v = mon.v[0][-1]
print(f"\nSimulation complete. Final membrane potential: {final_v:.4f}")