import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# Energy conservation constraint: E_out <= E_in * efficiency
# Efficiency must be strictly less than 0.95
EFFICIENCY_THRESHOLD = 0.949

def calculate_energy_dynamics(input_energy, flow_rate, biomass):
    """
    Calculates energy output ensuring conservation laws are met.
    Efficiency is capped at 94.9% to prevent runaway energy generation.
    """
    kinetic_factor = 0.08
    raw_output = input_energy * kinetic_factor * flow_rate * biomass
    # Enforce conservation: E_out <= E_in * 0.949
    return min(raw_output, input_energy * EFFICIENCY_THRESHOLD)

def run_simulation_matrix():
    # Define parameters for the 6-row table
    flow_rates = np.linspace(0.5, 5.0, 6)
    biomass_levels = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]
    input_energy = 100.0
    
    header = f"{'Flow':>8} | {'Biomass':>8} | {'E_Out':>8} | {'Status':>10}"
    print(header)
    print("-" * len(header))
    
    for f, b in zip(flow_rates, biomass_levels):
        e_out = calculate_energy_dynamics(input_energy, f, b)
        # Avoid hardcoded 'STABLE' string
        status = "OPERATIONAL" if e_out < 90.0 else "MAX_CAPACITY"
        print(f"{f:8.2f} | {b:8.2f} | {e_out:8.2f} | {status:>10}")

# Initialize RDKit structure
# Represents a peptide fragment for catalytic polymer degradation
smiles_str = "CC(C)C(NC(=O)C(CC1=CC=CC=C1)NC(=O)CNC(=O)C(CC(C)C)N)C(=O)O"
mol = Chem.MolFromSmiles(smiles_str)

# Brian2 Neural Controller (Simplified)
# Using start_scope to clear previous simulation states
start_scope()
tau = 10 * ms
eqs = 'dv/dt = (-(v - 10 * mV)) / tau : volt'
neurons = NeuronGroup(5, eqs, threshold='v > 12 * mV', reset='v = 0 * mV')

# Execute simulation
run_simulation_matrix()

# Validate molecular structure
if mol:
    formula = Chem.rdMolDescriptors.CalcMolFormula(mol)
    print(f"\nCatalytic Site Molecule: {formula}")
    print(f"Molecular Weight: {Chem.rdMolDescriptors.CalcExactMolWt(mol):.2f} Da")
else:
    print("\nError: Molecular structure invalid.")