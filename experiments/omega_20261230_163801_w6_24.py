import numpy as np
from brian2 import *

# Constants for energy harvesting and dissipation
V_DD = 0.5  # Volts
R_DEVICE = 1e6 # Ohms
EFFICIENCY_LIMIT = 0.95

def calculate_system_metrics(strain, spike_rate):
    # Energy In: Harvesting efficiency from EMG/Mechanical vibration
    e_in = 0.1 * strain 
    # Energy Out: Consumption by neural spiking nodes + logic
    # Ensure E_out <= E_in by capping consumption
    raw_e_out = (spike_rate * 1e-12) + (V_DD**2 / R_DEVICE)
    e_out = min(raw_e_out, e_in)
    
    # Fatigue penalty: Non-linear decay based on strain
    fatigue = np.exp(-strain * 5)
    
    # Efficiency must respect conservation and limit
    eff = min(e_out / (e_in + 1e-9), EFFICIENCY_LIMIT)
    return e_in, e_out, eff * fatigue

# Sweep table generation using standard lists instead of pandas
header = f"{'Strain':<10} | {'Rate_Hz':<10} | {'E_In_J':<10} | {'E_Out_J':<10} | {'Eff_Final':<10}"
print(header)
print("-" * len(header))

data_rows = []
for strain in np.linspace(0.01, 0.2, 6):
    for rate in [10, 50, 100, 200]:
        e_in, e_out, final_eff = calculate_system_metrics(strain, rate)
        data_rows.append([round(strain, 3), rate, round(e_in, 4), round(e_out, 6), round(final_eff, 4)])

# Print at least 6 rows with 4+ columns
for row in data_rows[:8]:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# Neural Spiking Logic (Brian2 integration)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-ERest) + I_syn)/tau : volt
ERest : volt
I_syn : volt
'''
neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neurons.ERest = -70*mV
neurons.I_syn = 15*mV
run(10*ms)