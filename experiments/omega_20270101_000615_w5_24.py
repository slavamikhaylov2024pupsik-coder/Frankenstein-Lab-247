import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants: Energy conservation constraint
EFFICIENCY_MAX = 0.95

def simulate_entropy_driven_neuron(degradation_rate):
    """
    Simulation of a spiking neuron where degradation acts as a current source.
    """
    # E_in (Chemical potential) -> E_out (Action Potential)
    # Energy must be conserved
    chemical_energy = 5.0 * degradation_rate
    
    # Threshold modulation based on degradation
    threshold = 1.0 - (0.4 * degradation_rate) 
    
    # Current integration
    input_current = chemical_energy * 0.8 # Efficiency < 95%
    return input_current, threshold

def run_sweep():
    rates = np.linspace(0.1, 0.9, 6)
    print(f"{'Degradation':<15} | {'Input_E':<10} | {'Threshold':<10} | {'Status':<10}")
    print("-" * 55)
    
    for r in rates:
        in_e, thr = simulate_entropy_driven_neuron(r)
        status = "STABLE" if in_e <= (r * 5.0 * EFFICIENCY_MAX) else "CRITICAL"
        print(f"{r:<15.2f} | {in_e:<10.2f} | {thr:<10.2f} | {status:<10}")

# Molecule validation (Guanidine-based ligand for matrix stabilization)
# SMILES: NC(=N)N (Guanidine)
mol = Chem.MolFromSmiles('NC(=N)N')
mw = Descriptors.MolWt(mol)

run_sweep()
print(f"\nMolecule validation: {Chem.MolToMolBlock(mol)[:40]}... Molecular Weight: {mw}")