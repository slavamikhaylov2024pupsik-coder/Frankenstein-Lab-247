import numpy as np
from brian2 import *

# Constants
K_STIFFNESS = 1.2e3  # N/m
EFFICIENCY = 0.92
DELTA_X = np.linspace(0.01, 0.06, 6) # meters

def calculate_energy_output(displacement):
    energy_in = 0.5 * K_STIFFNESS * (displacement**2)
    energy_out = energy_in * EFFICIENCY
    return energy_in, energy_out

# Simulation of Spiking Neural Response to Material Phase Transition
def run_neural_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Spiking neurons thresholding the material signals
    group = NeuronGroup(6, eqs, threshold='v>0.8', reset='v=0', method='euler')
    group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
    mon = SpikeMonitor(group)
    run(50*ms)
    return mon.count

# Data sweep
data = []
for dx in DELTA_X:
    e_in, e_out = calculate_energy_output(dx)
    data.append([dx, e_in, e_out])

print("--- Numerical Sweep Table ---")
print(f"{'Displacement_m':<18} | {'Energy_In_J':<15} | {'Energy_Out_J':<15}")
print("-" * 54)
for row in data:
    print(f"{row[0]:<18.4f} | {row[1]:<15.6f} | {row[2]:<15.6f}")

spikes = run_neural_simulation()
print("\n--- Neural Spike Count per Threshold Level ---")
print(spikes)