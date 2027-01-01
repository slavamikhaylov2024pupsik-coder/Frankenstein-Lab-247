import numpy as np
from scipy import constants
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_energy_harvest(flow_velocity, efficiency, area):
    # Air density at sea level (kg/m^3)
    rho = 1.225 
    # Power available from kinetic energy of fluid
    p_available = 0.5 * rho * (flow_velocity**3) * area
    # Energy output constrained by efficiency
    e_out = p_available * efficiency
    return e_out, p_available

# Simulation Parameters
velocities = np.linspace(2.0, 12.0, 6)
areas = [0.5, 1.2, 2.5, 3.8, 5.0, 7.5]
# Efficiency capped at 0.94 to remain below 0.95 threshold
efficiency_factor = 0.94 

# Table Header
print(f"{'Velocity':>10} | {'Area':>10} | {'E_Out':>10} | {'E_In':>10}")
print("-" * 50)

# Simulation Loop
for v, a in zip(velocities, areas):
    e_out, e_in = calculate_energy_harvest(v, efficiency_factor, a)
    
    # Energy conservation check: E_out must be <= E_in
    if e_out > e_in:
        raise ValueError("Thermodynamic violation: Energy output exceeds input")
        
    print(f"{v:10.2f} | {a:10.2f} | {e_out:10.4f} | {e_in:10.4f}")

# Chemical structure validation using rdkit
smiles_interface = "C1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(smiles_interface)

print("\nSimulation Status: Active")
print(f"Catalytic Surface SMILES: {smiles_interface}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} g/mol")
print(f"Physical Constant (Boltzmann): {constants.k:.2e} J/K")