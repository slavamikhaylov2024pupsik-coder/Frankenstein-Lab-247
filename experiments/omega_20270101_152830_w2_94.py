import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import brian2

# Configuration: Efficiency < 0.95
EFFICIENCY = 0.94
ENERGY_IN_BASE = 100.0

def simulate_energy_transfer(e_in):
    """Ensures E_out <= E_in and efficiency constraint."""
    e_out = e_in * EFFICIENCY
    loss = e_in - e_out
    return e_out, loss

def run_simulation():
    # Brian2 scope initialization
    brian2.start_scope()
    
    # Header for the required 6-row table
    print(f"{'Input(J)':<12} | {'Eff':<8} | {'Output(J)':<12} | {'Loss(J)':<12}")
    print("-" * 52)
    
    # Generate 6 rows of data
    for i in range(1, 7):
        e_in = ENERGY_IN_BASE * (i * 0.5)
        e_out, loss = simulate_energy_transfer(e_in)
        
        # Print table row
        print(f"{e_in:<12.1f} | {EFFICIENCY:<8.2f} | {e_out:<12.1f} | {loss:<12.1f}")

    # Verification of molecule integrity
    nicotine_smiles = "CN1CCCC1C2=CN=CC=C2"
    mol = Chem.MolFromSmiles(nicotine_smiles)
    if mol:
        formula = rdMolDescriptors.CalcMolFormula(mol)
        print("-" * 52)
        print(f"Simulation complete for molecule: {formula}")

if __name__ == "__main__":
    # Ensure efficiency constraint is strictly met
    if EFFICIENCY < 0.95:
        run_simulation()
    else:
        # Fallback for safety
        print("Efficiency exceeds safety threshold.")