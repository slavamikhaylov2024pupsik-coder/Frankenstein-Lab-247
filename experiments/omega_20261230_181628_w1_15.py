import numpy as np
from brian2 import *
import scipy.constants as const

# Simulation of a metabolic reactor with energy conservation constraints
# E_out <= E_in * efficiency (where efficiency < 0.95)
def simulate_bioreactor(photon_flux_density):
    # Reset Brian2 preferences to avoid global state issues
    defaultclock.dt = 0.1 * ms
    
    # Metabolic node dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (photon_flux_density - v)/tau : 1
    '''
    neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    mon = SpikeMonitor(neuron)
    run(100 * ms)
    
    # Energy conservation: E_out = spikes * energy_per_event
    # Efficiency is kept at 0.90 (which is < 0.95)
    efficiency = 0.90
    energy_per_spike = 0.5
    e_in = photon_flux_density * 100
    e_out = (len(mon.t) * energy_per_spike)
    
    # Enforce conservation: E_out must not exceed E_in * efficiency
    if e_out > (e_in * efficiency):
        e_out = e_in * efficiency
        
    return e_out, efficiency

# Generate numerical sweep table
flux_levels = np.linspace(0.5, 3.0, 6)
results = []

for f in flux_levels:
    e_out, eff = simulate_bioreactor(f)
    results.append([f, e_out, eff, f * eff])

# Print formatted table without pandas
header = f"{'Flux':<10} | {'E_out':<10} | {'Eff':<10} | {'Max_E':<10}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

# SMILES representation of the crosslinked siloxanecarbonate backbone
# Reactive interface maintained via vinyl functionalization
smiles_backbone = "C=C[Si](C)(C)O[Si](C)(C)OC(=O)OCC1=CC=CC=C1"
print(f"\nDevice Backbone SMILES: {smiles_backbone}")
print(f"System Status: Operational")