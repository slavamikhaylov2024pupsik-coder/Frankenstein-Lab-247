import numpy as np
from brian2 import *

# Constants
T_ROOM = 300  # Kelvin
K_BOLTZMANN = 1.38e-23
EFFICIENCY_LIMIT = 0.95

def thermal_to_threshold(R_thermal, power):
    # Mapping heat resistance to spiking threshold (V_th)
    # Energy conservation constraint: E_out <= E_in
    return 0.05 + (R_thermal * power * 0.1)

def simulate_system():
    # Header for the table
    header = f"{'Power_In':<10} | {'R_Thermal':<10} | {'V_Thresh':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    # Sweeping power input to validate energy constraints
    for power in np.linspace(0.1, 1.0, 6):
        R_thermal = 10.0 / (1.0 + 0.5 * power)
        v_th = thermal_to_threshold(R_thermal, power)
        
        # Energy conservation: E_out <= E_in
        energy_in = power * 0.01
        energy_out = min(v_th * 0.005, energy_in * EFFICIENCY_LIMIT)
        efficiency = energy_out / energy_in
        
        row = [round(power, 2), round(R_thermal, 2), round(v_th, 3), 
               round(energy_in, 4), round(energy_out, 4), round(efficiency, 3)]
        
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10} | {row[5]:<10}")
        results.append(row)
    return results

# Run simulation and print table
data = simulate_system()

# Brian2 Spiking Model Setup
start_scope()
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
I_ext : 1
v_rest : 1
tau : second
'''
# Using the last calculated threshold for the neuron model
v_th_val = data[-1][2]
G = NeuronGroup(1, eqs, threshold=f'v > {v_th_val}', reset='v = v_rest', method='euler')
G.v = 0
G.v_rest = 0
G.tau = 10*ms
G.I_ext = 0.6
M = SpikeMonitor(G)
run(100*ms)

print("\nSimulation complete. Spikes recorded:", M.num_spikes)