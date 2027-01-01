import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation logic: E_out <= E_in * efficiency
# Efficiency is set to 0.90 (90%), which is < 95%
EFFICIENCY = 0.90

def calculate_output(energy_in):
    """Ensures energy conservation and efficiency constraints."""
    return energy_in * EFFICIENCY

# Molecular weight calculation for system scaling
mol = Chem.MolFromSmiles('CN1C=CC2=C1C(=C(C=C2)O)C(=O)C')
mw_factor = Descriptors.MolWt(mol) / 100.0

# Simulation of energy dissipation over time using scipy
def energy_decay(t, e_in):
    return e_in * np.exp(-0.1 * t)

# Header for the required table
print(f"{'Energy_In(J)':<15} | {'Efficiency':<12} | {'Energy_Out(J)':<15} | {'System_Load'}")
print("-" * 65)

# Simulation loop generating 6 rows of data
for i in range(1, 7):
    e_in = float(i)
    e_out = calculate_output(e_in)
    
    # Calculate system load based on molecular weight factor and energy
    load = (e_out / e_in) * mw_factor
    
    # Print table rows
    print(f"{e_in:<15.2f} | {EFFICIENCY:<12.2f} | {e_out:<15.2f} | {load:.4f}")

# Final verification of energy conservation
final_e_in = 6.0
final_e_out = calculate_output(final_e_in)
assert final_e_out <= final_e_in, "Energy conservation violation detected"

# Verification of efficiency constraint
assert EFFICIENCY < 0.95, "Efficiency exceeds 95% limit"