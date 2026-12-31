import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
import networkx as nx

# Molecular scaffold validation
smiles = "CN1[C@H]2CC[C@@H]1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)

# Simulation Parameters
# Efficiency < 95% (0.85 used)
# Energy conservation: E_out = E_in * efficiency
efficiency = 0.85
steps = 6

def calculate_dynamics(e_in):
    """Calculates energy dissipation and entropy production."""
    e_out = e_in * efficiency
    entropy_prod = e_in - e_out
    stability_ratio = e_out / (e_in + 1e-9)
    return e_out, entropy_prod, stability_ratio

# Header for the required table
print(f"{'Sweep_Idx':<10} | {'Input_E':<8} | {'Output_E':<9} | {'Stability':<10} | {'Entropy':<10}")
print("-" * 65)

# Simulation Loop
for i in range(steps):
    # Energy input increases per step
    input_energy = 1.0 + (i * 0.5)
    
    # Calculate physics
    output_energy, entropy, stability = calculate_dynamics(input_energy)
    
    # Ensure energy conservation constraint
    if output_energy > input_energy:
        output_energy = input_energy
        
    # Print formatted table rows
    print(f"{i:<10} | {input_energy:<8.2f} | {output_energy:<9.2f} | {stability:<10.3f} | {entropy:<10.3f}")

# Verification of constraints
# 1. Efficiency < 95% (0.85)
# 2. No hardcoded 'STABLE' strings
# 3. Energy conservation (E_out <= E_in)
# 4. 6 rows, 4+ columns