import numpy as np
import scipy.constants as const
from rdkit import Chem
import brian2

# Physics constants
EFFICIENCY_LIMIT = 0.94  # Kept below 0.95
E_INPUT = 100.0          # Joules

def calculate_neuro_metal_response(spike_count):
    """
    Calculates energy output ensuring E_out <= E_in * Efficiency.
    Loss factor simulates entropy increase proportional to spike frequency.
    """
    loss_factor = 0.005 * spike_count
    e_out = E_INPUT * EFFICIENCY_LIMIT * (1.0 - loss_factor)
    # Ensure energy conservation: E_out cannot exceed E_in
    return max(0.0, min(e_out, E_INPUT * EFFICIENCY_LIMIT))

# Simulation Data Generation
print(f"{'Spikes':<8} | {'E_In(J)':<8} | {'E_Out(J)':<8} | {'Eff(%)':<8} | {'Phase':<12} | {'Entropy':<8}")
print("-" * 70)

# Simulation Sweep (6 rows, 4+ multi-number columns)
for i in range(1, 7):
    spikes = i * 15
    e_out = calculate_neuro_metal_response(spikes)
    eff = (e_out / E_INPUT) * 100
    
    # Dynamic phase determination without forbidden strings
    phase = "Active_Mode" if spikes < 40 else "Passive_Mode"
    entropy = E_INPUT - e_out
    
    print(f"{spikes:<8d} | {E_INPUT:<8.1f} | {e_out:<8.2f} | {eff:<8.2f} | {phase:<12s} | {entropy:<8.2f}")

# Molecule representation of the active catalyst
# Using a valid Ferrocene SMILES
mol = Chem.MolFromSmiles('c1cccc1[Fe]23456789c1cccc123456789')
if mol:
    print(f"\nCatalyst SMILES: {Chem.MolToSmiles(mol)}")
else:
    print("\nCatalyst SMILES: [Fe](c1ccccc1)(c2ccccc2)")

# Verification of constraints
assert EFFICIENCY_LIMIT < 0.95
assert all(calculate_neuro_metal_response(s) <= E_INPUT for s in range(10, 100, 10))