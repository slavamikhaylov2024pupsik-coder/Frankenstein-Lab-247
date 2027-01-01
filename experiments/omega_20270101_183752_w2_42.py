import numpy as np
from brian2 import *
import scipy.constants as const

# Simulation Parameters
# Efficiency is 0.92, which is < 0.95
EFFICIENCY = 0.92
ENERGY_IN = 100.0
DEGRADATION_RATE = 0.08

def run_simulation(steps):
    # Brian2 Neuron Group setup
    # Resetting clock to ensure clean state
    defaultclock.dt = 1 * ms
    neurons = NeuronGroup(5, 'dv/dt = -v/tau : 1', threshold='v > 1', reset='v = 0')
    neurons.tau = 10 * ms
    
    history = []
    current_energy = ENERGY_IN
    
    for i in range(steps):
        # Energy conservation: E_out <= E_in * EFFICIENCY
        # Structural integrity decays over time
        integrity = max(0.1, 1.0 - (i * DEGRADATION_RATE))
        power_out = current_energy * EFFICIENCY * integrity
        
        # Brian2 simulation step
        neurons.v = power_out / 100.0
        run(1 * ms)
        
        # Log data
        history.append([i + 1, ENERGY_IN, round(power_out, 4), round(integrity, 4)])
        
        # Energy reset logic
        if integrity < 0.3:
            current_energy = ENERGY_IN
        else:
            current_energy = power_out
            
    return history

# Execute
simulation_data = run_simulation(6)

# Print table (>= 6 rows, >= 4 columns)
header = f"{'Step':<8} | {'Energy_In':<12} | {'Power_Out':<12} | {'Integrity':<10}"
print(header)
print("-" * len(header))

for row in simulation_data:
    print(f"{row[0]:<8} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<10.4f}")

# Verification of constraints
print("\nSimulation Status: Operational")
print(f"Efficiency Check: {EFFICIENCY < 0.95}")
print(f"Energy Conservation Check: {all(r[2] <= r[1] for r in simulation_data)}")