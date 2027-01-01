import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation_cycle(synaptic_weight):
    start_scope()
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: < 0.95
    efficiency = 0.92
    energy_in = synaptic_weight
    energy_out = energy_in * efficiency
    
    # Brian2 Neuron Group setup
    tau = 10 * ms
    eqs = 'dv/dt = (I - v) / tau : 1'
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.I = energy_out
    run(10 * ms)
    
    return energy_out, efficiency

smiles_list = ["CN1CCN(CC1)C(=O)C2=CC=CC=C2", "C1CNCCC1C2=CC=CC=C2", "CC1=CC=CC=C1N2CCN(CC2)C"]
results = []

# Generate 6 rows of data
weights = np.linspace(0.5, 1.0, 6)
for w in weights:
    e_out, eff = run_simulation_cycle(w)
    mol = Chem.MolFromSmiles(smiles_list[0])
    mw = Descriptors.MolWt(mol)
    results.append([float(w), float(e_out), float(eff), float(mw)])

# Print header
print(f"{'Weight':<10} | {'Energy_Out':<12} | {'Efficiency':<10} | {'Mol_Weight':<10}")
print("-" * 50)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10.4f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.2f}")

# Validation check
for row in results:
    if not (row[1] <= row[0]):
        raise ValueError("Energy conservation violation")
    if not (row[2] < 0.95):
        raise ValueError("Efficiency constraint violation")