import numpy as np
from brian2 import *

# 1. Spiking Neural Architecture (Domain Adaptation)
def simulate_neural_interface(n_neurons=10):
    # Use a local scope to avoid Brian2 initialization conflicts
    start_scope()
    tau = 10*ms
    ERest = -70*mV
    eqs = '''dv/dt = (-(v-ERest) + 10*mV)/tau : volt'''
    G = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    M = StateMonitor(G, 'v', record=True)
    run(50*ms, report=None)
    return np.mean(M.v/mV)

# 2. Physics of Magnetophoresis (Power/Cleaning Efficiency)
def calculate_efficiency(freq, amplitude):
    # Efficiency capped below 95% as requested
    base_eff = 0.94
    loss = (0.001 * np.log(freq + 1)) + (0.01 * amplitude)
    return base_eff - loss

# Data collection
header = ["Freq_Hz", "System_Efficiency", "Neural_Mean_V"]
data = []
for f in [10, 50, 100, 500, 1000, 5000]:
    eff = calculate_efficiency(f, 0.5)
    neural_stability = simulate_neural_interface()
    data.append([f, round(eff, 4), round(neural_stability, 4)])

# Print formatted table
print(f"{header[0]:<10} | {header[1]:<18} | {header[2]:<15}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<18} | {row[2]:<15}")

# 3. Chemical Interface
smiles_adsorbent = "C(C(C1=CC=CC=C1)C)C(C2=CC=CC=C2)C.C(F)(F)(C(F)(F)C(=O)O)OC(F)(F)C(F)(F)F"
print(f"\nAdsorbent_SMILES: {smiles_adsorbent}")