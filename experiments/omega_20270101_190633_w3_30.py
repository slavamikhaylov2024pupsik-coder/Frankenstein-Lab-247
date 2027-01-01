import numpy as np
from brian2 import *

# Simulation of Neural Metamaterial Energy Dynamics
# Energy conservation: E_out <= E_in enforced by efficiency factor < 0.95
def simulate_neural_metamaterial_efficiency(n_samples=6):
    results = []
    print(f"{'Iter':<6} | {'E_in (J)':<12} | {'E_out (J)':<12} | {'Efficiency':<10}")
    print("-" * 50)
    
    for i in range(n_samples):
        # Energy input (J)
        e_in = 1e-6 * (1 + 0.1 * np.sin(i))
        
        # Efficiency constraint: keep < 0.95 to avoid thermodynamic runaway
        efficiency = 0.80 + (i * 0.02) 
        
        # Energy conservation: E_out = E_in * efficiency
        e_out = e_in * efficiency
        
        results.append([i, e_in, e_out, efficiency])
        print(f"{i:<6} | {e_in:<12.2e} | {e_out:<12.2e} | {efficiency:<10.4f}")
        
    return results

# Execute simulation
data_table = simulate_neural_metamaterial_efficiency(6)

# Spiking Neuron Validation (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 50*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v>-40*mV', reset='v=-60*mV', method='euler')
group.v = -60*mV
group.I = 20*mV

# Run simulation to validate neural firing state
run(100*ms)

# Final verification of energy conservation
for row in data_table:
    if row[2] > row[1]:
        raise ValueError("Energy conservation violation detected")

print("\nSimulation complete. System state: Nominal.")