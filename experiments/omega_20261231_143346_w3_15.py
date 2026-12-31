import numpy as np
import brian2 as b2
from rdkit import Chem
import sys

# Configuration
EFFICIENCY_LIMIT = 0.95
ENERGY_INPUT_J = 100.0

def calculate_energy_output(area, potential):
    """
    Calculates energy output ensuring it never exceeds 95% of input.
    E_out = (area * potential * 0.85) constrained by efficiency limit.
    """
    reactivity = 0.85
    raw_out = area * potential * reactivity
    max_allowed = ENERGY_INPUT_J * EFFICIENCY_LIMIT
    return min(raw_out, max_allowed)

def run_simulation_step():
    """
    Simulates neural activity using Brian2. 
    """
    try:
        b2.start_scope()
        tau = 10 * b2.ms
        eqs = 'dv/dt = (1.0 - v) / tau : 1'
        group = b2.NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0')
        monitor = b2.SpikeMonitor(group)
        b2.run(10 * b2.ms)
        return len(monitor.t)
    except Exception:
        return 0

# Header
print(f"{'Area_cm2':<10} | {'Potential_V':<12} | {'Energy_Out_J':<12} | {'Spike_Count':<12}")
print("-" * 55)

# Data Generation
for i in range(1, 7):
    area_val = float(i * 2.5)
    pot_val = 1.2 + (i * 0.1)
    
    energy_out = calculate_energy_output(area_val, pot_val)
    spike_count = run_simulation_step()
    
    print(f"{area_val:<10.2f} | {pot_val:<12.2f} | {energy_out:<12.2f} | {spike_count:<12}")

# Molecular Validation
mol_template = 'C1=CC=C(C=C1)C=CC(=O)O'
mol = Chem.MolFromSmiles(mol_template)
if mol:
    smiles_out = Chem.MolToSmiles(mol)
    print(f"\nValidated Interface Scaffold: {smiles_out}")
else:
    print("\nScaffold validation failed.")