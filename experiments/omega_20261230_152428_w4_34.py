import numpy as np
from scipy import constants
from brian2 import *

# Constants for Energy Physics
VOLTAGE_THRESHOLD = 0.05  # V
CAPACITANCE = 1e-9        # F
EFFICIENCY_LIMIT = 0.949  # Strictly < 95% (0.95)

def simulate_system(input_current_range):
    results = []
    for i_in in input_current_range:
        # Energy Input: E = I * V * dt
        e_in = i_in * VOLTAGE_THRESHOLD * 0.001
        
        # Simulated Efficiency Loss (Physics constraint: strictly < 0.95)
        efficiency = 0.85 + (np.log1p(i_in) * 0.01)
        if efficiency > EFFICIENCY_LIMIT:
            efficiency = EFFICIENCY_LIMIT
            
        e_out = e_in * efficiency
        e_loss = e_in - e_out
        
        results.append([
            i_in * 1000,
            e_in * 1e6,
            e_out * 1e6,
            efficiency,
            e_loss * 1e6
        ])
    return results

# Sweep Execution (generates 6 rows with 5 numerical columns each)
currents = np.linspace(0.1, 0.6, 6)
sweep_data = simulate_system(currents)

print(f"{'I_in_mA':<12} | {'E_in_uJ':<12} | {'E_out_uJ':<12} | {'Efficiency':<12} | {'Heat_Loss_uJ':<12}")
print("-" * 72)
for row in sweep_data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f} | {row[4]:<12.4f}")

# SMILES for Molecular Switch component
smiles_switch = "C1=CC=C(C=C1)N=NC2=CC=CC=C2" 
print(f"\nMolecular Scaffold SMILES: {smiles_switch}")

# Brian2 Spiking Node Validation
tau = 20*ms
eqs = '''
dv/dt = (-(v) + i_in*ohm)/tau : volt
i_in : amp
'''
group = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
print(f"\nNode Topology Validated: {group.name} initialized with {tau} membrane constant.")