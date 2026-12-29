import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular & Thermodynamic Parameters Setup
smiles_contaminant = "C(C(C(C(F)(F)F)(F)F)(F)F)(F)F" # Perfluorooctanoic acid fragment
mol = Chem.MolFromSmiles(smiles_contaminant)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print("--- TIENR SIMULATION RUN ---")
print(f"Target Molecule SMILES: {smiles_contaminant}")
print(f"Molecular Weight: {mw:.2f} g/mol, LogP: {logp:.2f}")

# 2. Parameter Sweep (Energy In vs Energy Out, Efficiency < 95%)
input_energies = np.linspace(100.0, 600.0, 6) # Joules
efficiencies = []
output_energies = []
degradation_rates = []

for e_in in input_energies:
    # Non-linear efficiency model constrained < 95%
    eff = 0.70 + 0.20 * (1.0 - np.exp(-e_in / 400.0))
    if eff > 0.94:
        eff = 0.94
    e_out = e_in * eff
    deg_rate = e_out / (mw * 0.1) # arbitrary mass degradation metric
    
    efficiencies.append(eff)
    output_energies.append(e_out)
    degradation_rates.append(deg_rate)

print("\nParameter Sweep Table (Energy Conservation Enforced):")
print(f"{'E_In_J':<10} | {'E_Out_J':<10} | {'Efficiency':<12} | {'Deg_Rate_mg_s':<15}")
print("-" * 55)
for e_in, e_out, eff, deg in zip(input_energies, output_energies, efficiencies, degradation_rates):
    print(f"{e_in:<10.1f} | {e_out:<10.2f} | {eff:<12.4f} | {deg:<15.4f}")

# 3. Spiking Neural Network (Brian2) for Electrochemical Control
start_scope()

# Neuron model representing stochastic MCU/fluctuation event handling
eqs = '''
dv/dt = (I_syn - v + 5.0 * sin(t*10*Hz)) / (10*ms) : 1
I_syn : 1
'''

neurons = NeuronGroup(10, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
neurons.v = 'rand()'
neurons.I_syn = 'i * 0.2'

# Monitor
spike_mon = SpikeMonitor(neurons)
rate_mon = PopulationRateMonitor(neurons)

run(50 * ms)

mean_rate = float(np.mean(rate_mon.rate))
total_spikes = int(spike_mon.num_spikes)

print(f"\nSNN Simulation completed. Total spikes recorded: {total_spikes}")
print(f"Mean population firing rate: {mean_rate:.2f} Hz")
print(f"Validation Metric - Mean Firing Rate vs Total Spikes Ratio: {mean_rate / max(1, total_spikes):.4f}")