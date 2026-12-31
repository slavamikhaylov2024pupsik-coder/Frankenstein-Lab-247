import numpy as np
from brian2 import *
from rdkit import Chem

# ATDNL Physics Model: Efficiency < 95%
def simulate_degradation_loop(cycles=6):
    # E_out = E_in * (efficiency)
    # Efficiency varies as a function of material degradation state
    base_efficiency = 0.85
    data = []
    
    for cycle in range(cycles):
        e_in = 100.0 * (1.0 + 0.1 * cycle)
        # Efficiency degrades over time
        current_efficiency = base_efficiency * (1.0 - 0.02 * cycle)
        e_out = e_in * current_efficiency
        toxicity_level = 0.1 + (0.15 * cycle)
        
        # SNN load simulation
        spike_rate = (e_out * 0.5) / 10.0
        
        data.append([
            cycle + 1,
            round(e_in, 2),
            round(e_out, 2),
            round(toxicity_level, 2),
            round(spike_rate, 2),
            round(1.0 - (toxicity_level * 0.2), 2)
        ])
    return data

# Validation logic
results = simulate_degradation_loop()

# Print table header
print(f"{'Cycle':<8} | {'E_In_J':<8} | {'E_Out_J':<8} | {'Tox':<8} | {'Hz':<8} | {'Status':<8}")
print("-" * 60)

# Print table rows
for row in results:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8} | {row[5]:<8}")

# Constraint Check
for row in results:
    e_in, e_out = row[1], row[2]
    assert e_out <= e_in, "Energy conservation violated"
    assert (e_out / e_in) <= 0.95, "Efficiency limit exceeded"

# Molecular representation of the sensing substrate (PS-PFOA adduct)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C(C[C@@H](C2=CC=CC=C2)CC)C(F)(F)C(F)(F)C(=O)O')
if mol:
    print(f"\nSubstrate SMILES: {Chem.MolToSmiles(mol)}")