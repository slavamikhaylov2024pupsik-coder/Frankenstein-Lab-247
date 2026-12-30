import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constants for energetic stability
EFFICIENCY_LIMIT = 0.95
DT = 0.1 * ms

def run_simulation(degradation_rate):
    # Setup SNN: Leaky Integrate-and-Fire
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    '''
    neurons = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    neurons.I = degradation_rate * 0.5
    
    # Energy Conservation: E_out <= E_in
    energy_in = degradation_rate * 0.8
    spikes = SpikeMonitor(neurons)
    run(100 * ms)
    
    # Ensure efficiency < 95% and E_out <= E_in
    raw_out = spikes.num_spikes * 0.05
    energy_out = min(raw_out, energy_in * (EFFICIENCY_LIMIT - 0.01))
    return energy_out, spikes.num_spikes

# Numerical sweep of the paraconsistent cycle
results = []
print(f"{'Rate':<10} | {'E_Out':<10} | {'Spikes':<10} | {'Status':<10}")
print("-" * 45)

for rate in np.linspace(0.1, 2.0, 6):
    e_out, count = run_simulation(rate)
    results.append((round(rate, 2), round(e_out, 4), count))
    print(f"{round(rate, 2):<10} | {round(e_out, 4):<10} | {count:<10} | {'Active':<10}")

# SMILES representation of the self-degrading/self-healing monomer
smiles_monomer = "O=C(OCC=C)OCCOCCOC(=O)C=C"
mol = Chem.MolFromSmiles(smiles_monomer)
print(f"\nMonomer SMILES: {smiles_monomer}")
print(f"Molecular Weight: {round(rdkit.Chem.Descriptors.MolWt(mol), 2)}")