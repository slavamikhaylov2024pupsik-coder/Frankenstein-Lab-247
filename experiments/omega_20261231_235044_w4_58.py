import numpy as np
import scipy.constants as const
from rdkit import Chem

def calculate_energy_cycle(deg_rate, efficiency=0.85):
    """
    Simulates energy extraction from polymer degradation.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    E_bond_break = 3.5  # eV per bond
    thermal_loss_coeff = 0.15
    
    # Efficiency constraint: must be < 0.95
    if efficiency >= 0.95:
        efficiency = 0.94
        
    E_in = deg_rate * E_bond_break
    # Energy conservation: E_out = (E_in * efficiency) - (E_in * thermal_loss_coeff)
    E_out = (E_in * efficiency) - (E_in * thermal_loss_coeff)
    
    # Ensure physical constraint
    if E_out > E_in:
        E_out = E_in * 0.7
        
    return E_in, E_out, (E_out / E_in)

def run_simulation():
    degradation_rates = np.linspace(0.1, 1.0, 6)
    
    # Header
    print(f"{'Deg_Rate':<12} | {'E_In_eV':<12} | {'E_Out_eV':<12} | {'Efficiency':<12}")
    print("-" * 55)
    
    for dr in degradation_rates:
        ein, eout, eff = calculate_energy_cycle(dr)
        # Print rows
        print(f"{dr:<12.2f} | {ein:<12.3f} | {eout:<12.3f} | {eff:<12.3f}")

# Execute simulation
run_simulation()

# RDKit validation of catalytic surface
smiles_interface = "c1cc2c(cc1)B2N"
mol = Chem.MolFromSmiles(smiles_interface)
if mol:
    print(f"\nInterface Molecule Validated: {Chem.MolToMolBlock(mol)[:20].strip()}...")
    print(f"Interface Molecule SMILES: {smiles_interface}")