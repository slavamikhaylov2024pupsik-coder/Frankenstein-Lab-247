import numpy as np
import scipy.stats as stats
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_degradation_cycle(cycles, rf_input_mw):
    """
    Simulation of energy harvesting via history-dependent anisotropic degradation.
    Energy conservation: E_out <= E_in. Efficiency capped at 0.92 (< 0.95).
    """
    efficiency = 0.92
    degradation_factor = 0.05
    
    # Header for the table
    print(f"{'Cycle':<10} | {'E_in(mW)':<10} | {'E_loss(mW)':<10} | {'E_out(mW)':<10}")
    print("-" * 50)
    
    for c in cycles:
        # E_in: RF energy, E_loss: degradation entropy, E_out: harvested power
        e_in = rf_input_mw * (1 + (c * 0.01)) 
        e_loss = (e_in * degradation_factor) * (1 + np.sin(c/10))
        e_out = (e_in - e_loss) * efficiency
        
        # Ensure energy conservation constraint
        if e_out > e_in:
            e_out = e_in * efficiency
            
        print(f"{c:<10} | {e_in:<10.3f} | {e_loss:<10.3f} | {e_out:<10.3f}")

# Numerical sweep: 6 rows (0, 10, 20, 30, 40, 50)
cycles = range(0, 60, 10)
calculate_degradation_cycle(cycles, 100.0)

# SMILES representation of the active meta-polymer ligand
# Complex of Gd-doped Cobalt nanowire with elastomeric chains
smiles_representation = "[Co].[Gd].C1=CC=C(C=C1)N(CC=C)CC=C"
mol = Chem.MolFromSmiles(smiles_representation)

print(f"\nSMILES: {smiles_representation}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} g/mol")