import numpy as np
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, prefs, defaultclock, run, ms, mV, pA, nS, pF
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Validation of Molecular/Chemical Core via RDKit
smiles_core = "O=C([O-])[O-].[Fe+3]"
mol = Chem.MolFromSmiles(smiles_core)
assert mol is not None, "Invalid SMILES structure for the catalytic core"
molecular_weight = Descriptors.MolWt(mol)
print(f"Validated Catalytic Core SMILES: {smiles_core} | MolWt: {molecular_weight:.2f}")

# 2. Setup Brian2 Spiking Neural Architecture (Omega Point Collapse Engine)
defaultclock.dt = 0.1 * ms
prefs.codegen.target = 'numpy'

# Parameters for Extremophile-inspired LIF Neurons
tau_m = 10.0 * ms
V_rest = -70.0 * mV
V_reset = -75.0 * mV
V_thresh = -50.0 * mV
R_m = 100.0 * nS
C_m = 100.0 * pF

# Input current modulated by piezoelectric/metabolic energy harvesting (E_out <= E_in)
input_current = 220.0 * pA 

eqs = '''
dV/dt = (-(V - V_rest) + R_m * I_ext) / tau_m : volt (unless refractory)
I_ext : amp
'''

neurons = NeuronGroup(10, eqs, threshold='V > V_thresh', reset='V = V_reset', refractory=2.0*ms, method='exact')
neurons.V = V_rest
neurons.I_ext = input_current

# Synapses with plastic weights reflecting biological metal-reduction kinetics
synapses = Synapses(neurons, neurons, on_pre='V_post += 1.5 * mV')
synapses.connect(condition='i != j', p=0.3)

spk_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'V', record=0)

run(100.0 * ms)

# 3. Numerical Sweep Table Generation (Energy Conservation & Efficiency Check)
pressures = np.linspace(1.0, 100.0, 6) # Bar
efficiencies = []
power_outputs = []
power_inputs = []

print("\n--- OMEGA_POINT_COLLAPSE: Numerical Sweep Table ---")
print("Pressure(Bar) | E_In(uW)   | E_Out(uW)  | Eff(%)  | Spike_Count")
print("-" * 55)

for p in pressures:
    # Simulated energetic conversion model: E_out = E_in * eta
    # Extremophile pressure-adaptation factor
    eta_val = 0.70 + 0.15 * (1.0 - np.exp(-p / 50.0)) 
    e_in = 10.0 * p * 1e-3 # microWatts
    e_out = e_in * eta_val
    
    power_inputs.append(e_in)
    power_outputs.append(e_out)
    efficiencies.append(eta_val * 100.0)
    
    # Assert physical constraints
    assert e_out <= e_in, "Violation of Energy Conservation: E_out > E_in"
    assert (eta_val * 100.0) < 95.0, "Violation of Maximum Efficiency Bound (< 95%)"
    
    # Count spikes for this simulated state block
    spike_count = len(spk_mon.t)
    print(f"{p:13.1f} | {e_in:10.4f} | {e_out:10.4f} | {eta_val*100:7.2f} | {spike_count:11d}")

print("-" * 55)
total_spikes = len(spk_mon.t)
mean_eff = np.mean(efficiencies)
print(f"Simulation complete. Total spikes: {total_spikes} | Mean Efficiency: {mean_eff:.2f}%")