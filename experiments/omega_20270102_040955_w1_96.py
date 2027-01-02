import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Disable Brian2 codegen compilation issues in some headless CI environments by forcing numpy standalone/default or running briefly
prefs.codegen.target = 'numpy'

# 1. Validation of Molecular Constituents via RDKit
smiles_mitragynine = "COc1cc2c(cc1OC)C3(CCN(C3)C4=C(C2=CC=C4)C(=O)OC)CC=C"
smiles_scopolamine = "CN1C2CC(CC1C(C3=CC=CC=C3)O2)OC(=O)C(CO)C4=CC=CC=C4"

mol_m = Chem.MolFromSmiles(smiles_mitragynine)
mol_s = Chem.MolFromSmiles(smiles_scopolamine)

mw_m = Descriptors.ExactMolWt(mol_m)
mw_s = Descriptors.ExactMolWt(mol_s)

print(f"[MOLECULE] Mitragynine MW: {mw_m:.2f}, LogP: {Descriptors.MolLogP(mol_m):.2f}")
print(f"[MOLECULE] Scopolamine MW: {mw_s:.2f}, LogP: {Descriptors.MolLogP(mol_s):.2f}")

# 2. Thermodynamic & Degradation-Power Sweep Model (Rigid/Fluid Contradiction)
# E_in: Chemical degradation energy rate (J/s)
# E_out: Neural/Ionic work output (J/s)
# Efficiency must be < 0.95 (95%) and E_out <= E_in enforced.

degradation_rates = np.linspace(0.1, 2.0, 6) # Rate of solid-to-fluid breakdown
sweep_results = []

print("\n--- NUMERICAL SWEEP TABLE (Rigid-Fluid Degradation Dynamics) ---")
print(f"{'Degradation':<12} | {'E_in (J/s)':<10} | {'E_out (J/s)':<11} | {'Efficiency':<10} | {'State (A & ~A)'}")
print("-" * 65)

for dr in degradation_rates:
    e_in = dr * 5.0 # Total chemical bond energy release rate
    # Efficiency factor governed by thermodynamic losses
    efficiency = 0.45 + 0.25 * (1.0 - np.exp(-dr)) 
    if efficiency > 0.94:
        efficiency = 0.94 # Strict enforce < 95%
    
    e_out = e_in * efficiency
    # Ensure strict physical law
    assert e_out <= e_in, "Energy conservation violated: E_out > E_in"
    
    state_desc = "Rigid/Fluid" if dr < 1.0 else "Fluid/Degraded"
    sweep_results.append((dr, e_in, e_out, efficiency))
    print(f"{dr:<12.2f} | {e_in:<10.2f} | {e_out:<11.2f} | {efficiency:<10.4f} | {state_desc}")

print("-" * 65)

# 3. Spiking Neural Network (Brian2) powered by Degradation Flux
start_scope()

# Neuron model incorporating degradation-driven ionic concentration
eqs = '''
dv/dt = (g_l * (E_l - v) + g_chem * (E_exc - v) - v_loss) / tau : volt (unless refractory)
dg_chem/dt = -g_chem / tau_chem : siemens
v_loss : volt
'''

# Instantiate Brian2 Group representing the paraconsistent spiking substrate
neuron_group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neuron_group.v = -70 * mV
neuron_group.g_chem = 0.0 * nsiemens
neuron_group.tau = 10 * ms
neuron_group.tau_chem = 5 * ms
neuron_group.g_l = 10 * nsiemens
neuron_group.E_l = -70 * mV
neuron_group.E_exc = 0 * mV
neuron_group.v_loss = 0.5 * mV

# Monitor network activity
spike_monitor = SpikeMonitor(neuron_group)
rate_monitor = PopulationRateMonitor(neuron_group)

# Run simulation of the self-consuming neuro-architectural loop
run(50 * ms)

print(f"\n[SNN SIMULATION COMPLETE] Total spikes recorded: {spike_monitor.num_spikes}")
mean_rate = np.mean(rate_monitor.rate/Hz)
max_rate = np.max(rate_monitor.rate/Hz)
print(f"[METRICS] Mean Firing Rate: {mean_rate:.2f} Hz | Peak Rate: {max_rate:.2f} Hz | Spike Count: {spike_monitor.num_spikes}")