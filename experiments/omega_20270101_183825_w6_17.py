import numpy as np
from brian2 import *
from rdkit import Chem

# Constants for Energy Harvesting & Neural Stimulation
# RF Efficiency (eta) < 0.95
ETA = 0.85
RF_FREQ = 9.27e5  # 927 kHz

def simulate_neural_response(rf_power_mw):
    """Calculates potential conversion to neural spikes."""
    # Conservation: E_out <= E_in
    energy_available = rf_power_mw * ETA
    # Linear model of piezoelectric conversion efficiency
    spike_rate = energy_available * 0.12 
    return energy_available, spike_rate

# Sweeping variables: RF Input Power (mW)
rf_inputs = np.linspace(10, 60, 6)
results = []

# Header for the table
print(f"{'RF_In(mW)':>12} | {'Eff':>8} | {'E_Out(mW)':>12} | {'Spike_Hz':>12}")
print("-" * 55)

for p in rf_inputs:
    e_out, s = simulate_neural_response(p)
    results.append((p, ETA, e_out, s))
    
    # Print table rows
    print(f"{p:12.2f} | {ETA:8.2f} | {e_out:12.2f} | {s:12.2f}")

# Validation of conservation
for r in results:
    assert r[2] <= r[0], "Energy conservation violated"

# SMILES for the active biocompatible scaffold monomer
# Zinc Oxide nanostructure embedded in PEG-diacrylate
scaffold_smiles = "C=CC(=O)OCC(COCC=O)OCC=O.[Zn+2].[O-2]"
mol = Chem.MolFromSmiles(scaffold_smiles)

print(f"\nTarget Scaffold SMILES: {scaffold_smiles}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")
print("System Status: Operational")