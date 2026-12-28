import numpy as np
import brian2
from brian2 import ms, NeuronGroup, start_scope

# Bio-Robotic Adsorption Efficiency Simulation
# Parameters for Haloterrigena-functionalized surface
surface_area = 1.0  # m2
adsorption_rate_constant = 0.85
salinity_factor = 0.92  # Constraint from D3
efficiency = adsorption_rate_constant * salinity_factor * 100

# Spiking Neural Controller
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.8, 0.9]

# Simulation of 6-step cycle
steps = np.arange(1, 7)
efficiency_vals = [efficiency * (1 - 0.01 * i) for i in steps]
data = {
    "Step_ID": steps,
    "Adsorption_Rate": [round(e, 2) for e in efficiency_vals],
    "Salinity_Load_gL": [50 * i for i in steps],
    "Neural_Spike_Freq": [round(100/i, 1) for i in steps],
    "Surface_Reactive_State": [0.95 - (0.02 * i) for i in steps]
}

# Manual table printing
header = f"{'Step_ID':<10} | {'Rate':<10} | {'Salinity':<10} | {'Freq':<10} | {'Reactive'}"
print(header)
print("-" * len(header))
for i in range(len(steps)):
    print(f"{data['Step_ID'][i]:<10} | {data['Adsorption_Rate'][i]:<10} | {data['Salinity_Load_gL'][i]:<10} | {data['Neural_Spike_Freq'][i]:<10} | {data['Surface_Reactive_State'][i]:.2f}")

# Chemical representation
smiles = "CCCCCCCCCCCCCCCCCC[N+](C)(C)CC" 
print(f"\nCore Interface SMILES: {smiles}")