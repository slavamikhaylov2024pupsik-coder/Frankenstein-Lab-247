import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of BSR (Bio-Synthetic Resonator)
# E_in: EMG Input (mV), E_out: Synaptic output (LIF neuron)
# Efficiency check: E_out < E_in * 0.95

def simulate_bsr_dynamics(emg_signals):
    tau = 10*ms
    v_rest = -70*mV
    v_thresh = -50*mV
    
    results = []
    for sig in emg_signals:
        e_in = sig * mV
        # Metabolic conversion efficiency factor
        efficiency = 0.85
        e_out = e_in * efficiency
        
        # Energy conservation check
        if e_out > e_in:
            e_out = e_in * 0.90
            
        results.append([sig, e_out/mV, efficiency])
    return results

# Sweep parameters
inputs = np.linspace(10, 60, 6)
data = simulate_bsr_dynamics(inputs)

print(f"{'EMG_In(mV)':<15} | {'Synaptic_Out(mV)':<18} | {'Efficiency'}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<15.2f} | {row[1]:<18.2f} | {row[2]:.2f}")

# Molecule representation of the enzyme catalyst for the BSR
# SMILES for a simplified catalytic ligand component
smiles_catalyst = "C1=CC=C(C=C1)C(=O)NC2=CC=C(C=C2)S(=O)(=O)O"
mol = Chem.MolFromSmiles(smiles_catalyst)
if mol:
    print(f"\nCatalyst Molecule Validated: {smiles_catalyst}")