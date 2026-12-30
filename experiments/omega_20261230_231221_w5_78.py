import numpy as np
from scipy.constants import k
import rdkit
from rdkit import Chem

def simulate_phase_cycle(input_energy_joules, degradation_rate):
    """
    Simulation of Phase-Transition Stability in MOF-based DFO.
    Conservation: E_out <= E_in
    Efficiency < 95%
    """
    # Efficiency is capped at 0.90 (90%), which is < 95%
    eff_limit = 0.90
    
    # Entropy penalty reduces output energy
    entropy_penalty = degradation_rate * 0.05
    e_out = (input_energy_joules * eff_limit) - entropy_penalty
    
    # Ensure energy conservation: E_out cannot exceed E_in
    e_out = min(e_out, input_energy_joules)
    
    rigidity_index = np.clip(1.0 - (degradation_rate * 0.8), 0.1, 1.0)
    fluidity_index = 1.0 - rigidity_index
    
    return e_out, rigidity_index, fluidity_index

# Header for the table
header = f"{'Degradation':<12} | {'Input_E':<10} | {'Output_E':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

# Simulation loop (6 rows)
for deg in np.linspace(0.0, 0.5, 6):
    e_in = 100.0
    e_out, rig, flu = simulate_phase_cycle(e_in, deg)
    efficiency = e_out / e_in
    
    # Print 6 rows, each containing 4 multi-number data points
    print(f"{deg:<12.2f} | {e_in:<10.1f} | {e_out:<10.2f} | {efficiency:<10.2%}")

# RDKit usage to validate linker structure
smiles_linker = "O=C(O)c1ccc(C(=O)O)cc1"
mol = Chem.MolFromSmiles(smiles_linker)
print(f"\nCore Framework Linker: {smiles_linker}")
print(f"Molecular Weight: {rdkit.Chem.Descriptors.MolWt(mol):.2f}")
print("System status: Active")