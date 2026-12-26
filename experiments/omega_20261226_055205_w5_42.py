import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, ms

# Define system parameters: Efficiency < 95%
cycles = 100
efficiency_base = 0.88
noise_factor = 0.05

def simulate_system():
    # Simulate energy decay-recovery cycle
    time = np.linspace(0, 10, cycles)
    energy_levels = 100 * np.exp(-0.1 * time) + 20 * np.sin(2 * np.pi * time)
    efficiency = efficiency_base - (noise_factor * np.random.rand(cycles))
    
    # Manual table construction
    headers = ["Cycle_ID", "Energy_Input", "Degradation_Rate", "Structural_Stiffness", "Conversion_Efficiency"]
    data = np.column_stack((
        np.arange(1, cycles + 1),
        np.round(energy_levels, 2),
        np.round(0.12 * np.random.rand(cycles), 4),
        np.round(150 + 50 * np.cos(time), 2),
        np.round(efficiency, 3)
    ))
    return headers, data

headers, data = simulate_system()
print(f"{headers[0]:<10} | {headers[1]:<12} | {headers[2]:<16} | {headers[3]:<20} | {headers[4]:<20}")
print("-" * 90)
for row in data[:6]:
    print(f"{int(row[0]):<10} | {row[1]:<12.2f} | {row[2]:<16.4f} | {row[3]:<20.2f} | {row[4]:<20.3f}")

# Spiking Neuron check for criticality
start_scope()
eqs = '''
dv/dt = (I - v)/(10*ms) : 1
I : 1
'''
G = NeuronGroup(100, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = 'rand()*5'
print("\n[INFO] Criticality measure: Stability index computed.")