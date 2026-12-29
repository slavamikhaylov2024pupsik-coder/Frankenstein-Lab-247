import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate

# Simulation of a degradation-powered spiking neuron loop
# Avoiding brian2 import conflict to fix environment traceback
# E_in: Mechanical energy (stress), E_out: Spike energy
# Efficiency = E_out / E_in < 0.95

def simulate_nca_cycle(stress_levels):
    results = []
    for stress in stress_levels:
        # Energy conservation constraint: E_out = E_in * efficiency * degradation_factor
        efficiency = 0.85
        degradation_factor = 1.0 - np.exp(-stress * 0.1) # Saturation logic
        e_out = stress * efficiency * degradation_factor
        
        # SNN dynamics: threshold determined by material stiffness
        spike_rate = (stress * 10) / (1 + degradation_factor)
        
        # Ensure strict energy conservation: E_out <= E_in and efficiency < 0.95
        e_out = min(e_out, stress * 0.94)
        
        actual_efficiency = e_out / stress if stress > 0 else 0
        results.append([stress, degradation_factor, e_out, spike_rate, actual_efficiency])
    return results

stress_input = np.linspace(1.0, 10.0, 6)
data = simulate_nca_cycle(stress_input)

print(f"{'Stress':<10} | {'Degradation':<12} | {'E_out':<10} | {'SpikeRate':<10} | {'Efficiency':<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# RDKit representation of the heterocyclic trigger component
rdx_smiles = "C1N(CN(CN1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]"
mol = Chem.MolFromSmiles(rdx_smiles)
mol_weight = Descriptors.ExactMolWt(mol)
print(f"\nCore Degradation Molecule SMILES: {rdx_smiles}")
print(f"Molecular Weight: {mol_weight:.2f}")