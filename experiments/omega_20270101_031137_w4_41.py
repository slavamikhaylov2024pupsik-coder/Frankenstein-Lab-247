import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical validation of target xenobiotic / pollutant degradation target
# Target Molecule SMILES: Bisphenol A (endocrine disruptor model)
smiles_target = "CC(C)(C1=CC=C(C=C1)O)C2=CC=C(C=C2)O"
mol = Chem.MolFromSmiles(smiles_target)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print("--- RDKit Molecule Validation ---")
print(f"Target SMILES: {smiles_target}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}")

# 2. Spiking Neural Architecture (Brian2) simulating cortical hierarchy for sensor-driven bioreactor
start_scope()

# Parameters for spiking neurons with tunable bandwidth
tau_m = 20 * ms
v_rest = -65 * mV
v_thresh = -50 * mV
v_reset = -70 * mV

# Input Poisson group simulating electrochemical sensor array
input_rates = 120 * Hz
sensor_input = PoissonGroup(10, rates=input_rates)

# Cortical minicolumn hierarchy: Layer 1 (Feature Extraction) & Layer 2 (Context Control)
eqs = '''
dv/dt = (v_rest - v + R * I_input) / tau_m : volt (unless refractory)
I_input : volt
R : 1
'''

layer1 = NeuronGroup(20, eqs, threshold='v > v_thresh', reset='v = v_reset', method='exact', refractory=5*ms)
layer1.v = v_rest
layer1.R = 1.5

# Synaptic connections with weights
S = Synapses(sensor_input, layer1, on_pre='v += 2 * mV')
S.connect(p=0.4)

# Monitor
spk_mon = SpikeMonitor(layer1)
rate_mon = PopulationRateMonitor(layer1)

# Run simulation
run(100 * ms)

print("\n--- Spiking Neural Network (Brian2) Diagnostics ---")
print(f"Total spikes recorded in Layer 1: {spk_mon.num_spikes}")
print(f"Mean population firing rate: {np.mean(rate_mon.rate):.2f} Hz")

# 3. Energy Conservation & Parameter Sweep Table (Electrochemical Bio-Node Efficiency)
# E_out <= E_in, Efficiency < 95%
def sweep_bioreactor_efficiency(current_density_mA_cm2):
    # Electrochemical degradation efficiency model
    # Max theoretical efficiency capped at 88.5% due to thermodynamic overpotential
    max_eff = 88.5
    eff = max_eff * (1.0 - np.exp(-0.15 * current_density_mA_cm2))
    
    # Energy input (mW/cm2) vs Energy recovered/bound in biomass (mW/cm2)
    e_in = current_density_mA_cm2 * 5.0 # V * I model proxy
    e_out = e_in * (eff / 100.0)
    return e_in, e_out, eff

currents = np.linspace(1.0, 6.0, 6)
sweep_data = []

for c in currents:
    ein, eout, efficiency = sweep_bioreactor_efficiency(c)
    sweep_data.append([
        round(float(c), 2),
        round(float(ein), 2),
        round(float(eout), 2),
        round(float(efficiency), 2),
        round(float(ein - eout), 2)
    ])

print("\n--- BESRN Numerical Sweep Table (6 rows) ---")
header = f"{'Current (mA/cm2)':<18} | {'Energy In (mW/cm2)':<20} | {'Energy Out (mW/cm2)':<21} | {'Efficiency (%)':<16} | {'Delta (In-Out)'}"
print(header)
print("-" * len(header))
for row in sweep_data:
    print(f"{row[0]:<18.2f} | {row[1]:<20.2f} | {row[2]:<21.2f} | {row[3]:<16.2f} | {row[4]:<14.2f}")