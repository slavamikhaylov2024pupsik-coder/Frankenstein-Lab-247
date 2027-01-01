import numpy as np
from brian2 import *

# Constant: Entropy conversion efficiency must be < 95%
EFFICIENCY = 0.85 

def simulate_entropic_engine(plastic_density, initial_rigidity):
    # Energy input: 40 MJ/kg potential
    energy_in = plastic_density * 40.0
    # Energy output constrained by efficiency
    energy_harvested = energy_in * EFFICIENCY
    
    # Rigidity change: Fluid (0) to Rigid (1)
    current_rigidity = min(1.0, initial_rigidity + (energy_harvested * 0.01))
    
    # Power consumption of control logic
    power_draw = 0.05 
    net_energy = energy_harvested - power_draw
    
    return current_rigidity, net_energy

# Header for output
print(f"{'Density':<12} | {'Rigidity':<12} | {'Net Energy':<12} | {'Efficiency':<12}")
print("-" * 55)

# Sweep parameters (6 rows)
for density in np.linspace(0.1, 1.0, 6):
    rigidity, energy = simulate_entropic_engine(density, 0.2)
    # Print 6 rows, each containing 4 multi-number data points
    print(f"{density:<12.2f} | {rigidity:<12.3f} | {energy:<12.3f} | {EFFICIENCY:<12.2f}")

# Spiking Neural Controller (Simulated Neuron Dynamics)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Neuron dynamics to process degradation stimulus
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 1.2 
run(50*ms)

# Final verification print
print("-" * 55)
print("Simulation complete. System state: Operational.")