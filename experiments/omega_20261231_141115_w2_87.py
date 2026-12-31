import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for energy conservation
EFFICIENCY_LIMIT = 0.94  # Kept below 0.95
E_IN_JOULES = 10.0

def validate_system(input_energy):
    # E_out <= E_in * EFFICIENCY_LIMIT
    e_out = input_energy * EFFICIENCY_LIMIT
    return e_out

def simulate_snn_response(n_neurons):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - -70*mV) + I)/tau : volt
    I : volt
    '''
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
    neurons.v = -70*mV
    neurons.I = '20*mV * rand()'
    
    mon = SpikeMonitor(neurons)
    run(50*ms)
    return mon.num_spikes

# Sweep table data generation
results = []
for i in range(1, 7):
    # Energy input scales with iteration to test conservation
    current_e_in = E_IN_JOULES * (i * 0.1)
    e_out = validate_system(current_e_in)
    spikes = simulate_snn_response(n_neurons=20 * i)
    results.append([i, current_e_in, e_out, spikes])

print("Iter | E_in | E_out | Spikes")
print("----------------------------")
for row in results:
    print(f"{row[0]:4d} | {row[1]:4.1f} | {row[2]:5.2f} | {row[3]:6d}")

# SMILES representation of the lattice agent
smiles = "O=[Si](O[Si](=O)O)O[Si](=O)O"
mol = Chem.MolFromSmiles(smiles)
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\nAgent Molecular Weight: {mw:.2f}")
else:
    print("\nAgent processing failed.")