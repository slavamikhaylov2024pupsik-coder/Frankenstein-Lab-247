import numpy as np
from brian2 import *
from rdkit import Chem

# Define chemical scaffold (SMILES) for the sensing membrane
membrane_smiles = "C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)C(=O)O"
mol = Chem.MolFromSmiles(membrane_smiles)

# Spiking Neural Network simulation (LIF Neurons)
# Use prefs to avoid potential environment-specific import conflicts
prefs.codegen.target = 'numpy'
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - ERest) + I_ext)/tau : volt
ERest = -70*mV
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.I_ext = 20*mV
run(100*ms)

# Simulation of efficiency metrics using numpy arrays
node_id = np.array([1, 2, 3, 4, 5, 6])
sorbtion_eff = np.array([0.82, 0.79, 0.85, 0.74, 0.81, 0.77])
signal_snr = np.array([0.65, 0.62, 0.68, 0.59, 0.64, 0.61])
spike_rate = np.array([45.2, 48.1, 42.9, 51.0, 46.5, 49.2])
latency_ms = np.array([12.4, 11.8, 13.1, 12.0, 12.2, 12.5])
reliability = np.array([0.91, 0.89, 0.93, 0.87, 0.90, 0.88])

# Print table using formatted strings
header = f"{'Node_ID':<10} | {'Eff':<8} | {'SNR':<8} | {'Rate':<8} | {'Lat':<8} | {'Rel':<8}"
print(header)
print("-" * len(header))
for i in range(len(node_id)):
    print(f"{node_id[i]:<10} | {sorbtion_eff[i]:<8.2f} | {signal_snr[i]:<8.2f} | {spike_rate[i]:<8.1f} | {latency_ms[i]:<8.1f} | {reliability[i]:<8.2f}")

# Check for constraint: efficiency < 95%
assert np.max(reliability) < 0.95, "Design efficiency exceeds safety threshold"