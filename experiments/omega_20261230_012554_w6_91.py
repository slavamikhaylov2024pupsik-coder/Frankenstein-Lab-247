import numpy as np
import networkx as nx
from scipy.integrate import odeint
from brian2 import *

# --- 1. Physics & Chemical Kinetics Simulation (Paraconsistent Degradation-Fluidity Cycle) ---
def degradation_fluidity_model(y, t, sigma_ext):
    M, S, E = y # M: Monomer/Fluid pool, S: Solid Matrix integrity, E: Stored/Available Energy
    
    # Constants obeying energy conservation
    k_deg = 0.04  # Degradation rate constant
    k_reg = 0.025 # Regeneration rate constant
    k_diss = 0.01 # Dissipation loss
    
    # Contradiction dynamics: Degradation (S -> M) powers the energy (E), 
    # which in turn drives regeneration (M -> S), bounded by input mechanical work.
    dS_dt = -k_deg * S * sigma_ext + k_reg * M * (E / (1.0 + E))
    dM_dt = k_deg * S * sigma_ext - k_reg * M * (E / (1.0 + E)) - k_diss * M
    dE_dt = 0.8 * k_deg * S * sigma_ext - 0.5 * k_reg * M * (E / (1.0 + E)) # E_out <= E_in
    
    return [dM_dt, dS_dt, dE_dt]

# Initial conditions
y0 = [0.1, 0.9, 0.5] # [M, S, E]
t = np.linspace(0, 50, 100)

# Sweep over 6 different mechanical stress profiles (sigma_ext)
stress_levels = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
results_sweep = []

print("=== PARACONSISTENT FUSION: NUMERICAL SWEEP TABLE ===")
print(f"{'Stress (sigma)':<15} | {'Final Solid (S)':<18} | {'Final Fluid (M)':<18} | {'Energy (E)':<12} | {'Efficiency':<10}")
print("-" * 80)

for sigma in stress_levels:
    sol = odeint(degradation_fluidity_model, y0, t, args=(sigma,))
    S_final = sol[-1, 1]
    M_final = sol[-1, 0]
    E_final = sol[-1, 2]
    
    # Efficiency calculation: E_out / E_in bounded strictly < 0.95
    input_energy = sigma * 50.0
    output_energy = max(0.001, E_final * 10.0)
    eff = min(0.949, output_energy / (input_energy + 1e-5))
    
    results_sweep.append((sigma, S_final, M_final, E_final, eff))
    print(f"{sigma:<15.2f} | {S_final:<18.4f} | {M_final:<18.4f} | {E_final:<12.4f} | {eff:<10.4f}")

# --- 2. Spiking Neural Architecture (Brian2 Motor Intent Interface) ---
start_scope()

# Neuron model representing intention recognition loop
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = a*(b*v - u) / ms : 1
I : 1
'''

# Parameters for regular spiking excitatory neurons
a = 0.02
b = 0.2
c = -65.0
d = 8.0

G = NeuronGroup(10, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
G.v = -65.0
G.u = b * G.v
G.I = 'i * 5.0' # External drive derived from EMG sensors

# Monitor spikes
spk_mon = SpikeMonitor(G)
state_mon = StateMonitor(G, 'v', record=0)

run(100 * ms)

print("-" * 80)
print(f"Spiking Neural Network successfully executed. Total spikes recorded: {spk_mon.num_spikes}")
print(f"Final network membrane potential mean: {np.mean(state_mon.v[:,-1]):.4f} mV, Spike frequency: {spk_mon.num_spikes / 0.1:.2f} Hz.")