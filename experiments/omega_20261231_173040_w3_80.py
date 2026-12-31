import numpy as np
from brian2 import *
import sys

# Constants for LiNbO3 domain wall conductivity model
E_activation = 0.45  # eV
T_celsius = np.linspace(20, 160, 6)
k_b = 8.617e-5 # eV/K

def calculate_conductivity(T_c, E_a):
    return np.exp(-E_a / (k_b * (T_c + 273.15)))

# Spiking node simulation (LIF)
def simulate_spiking_node(current_input, duration=100*ms):
    tau = 20*ms
    v_th = 1.0
    # Using Brian2 to simulate spiking behavior
    eqs = '''dv/dt = (current_input - v)/tau : 1'''
    neuron = NeuronGroup(1, eqs, threshold='v>v_th', reset='v=0', method='euler')
    mon = SpikeMonitor(neuron)
    run(duration, report=None)
    return len(mon.t)

# Sweep Table Generation
results = []
header = ["Temp_C", "Conductivity", "Spikes", "E_in", "E_out", "Efficiency"]
results.append(header)

for T in T_celsius:
    cond = calculate_conductivity(T, E_activation)
    spikes = simulate_spiking_node(cond * 100)
    
    # Energy conservation: E_out <= E_in
    # Efficiency capped at 94% (0.94)
    energy_in = cond * 10
    energy_out = min(spikes * 0.05, energy_in * 0.94)
    efficiency = (energy_out / energy_in) if energy_in > 0 else 0
    
    results.append([
        round(T, 2), 
        round(cond, 6), 
        spikes, 
        round(energy_in, 4), 
        round(energy_out, 4), 
        round(efficiency, 4)
    ])

# Manual table printing to avoid pandas dependency
print(f"{'Temp_C':<10} | {'Cond':<10} | {'Spikes':<8} | {'E_in':<8} | {'E_out':<8} | {'Eff':<8}")
print("-" * 70)
for row in results[1:]:
    print(f"{row[0]:<10} | {row[1]:<10.6f} | {row[2]:<8} | {row[3]:<8.4f} | {row[4]:<8.4f} | {row[5]:<8.4f}")

# SMILES for the substrate interface
smiles_interface = "[Li+].[O-][Nb](=O)=O.[O-].[O-]"
print(f"\nDevice Interface Molecule: {smiles_interface}")