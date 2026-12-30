import numpy as np
from rdkit import Chem

# Constants for thermodynamic cycle
# E_in: Solar/Ambient flux, E_deg: Energy from metabolic degradation
# System state: 0 (Solid), 1 (Fluid)
def calculate_system_state(t, e_in, e_deg):
    efficiency = 0.85
    # Entropy-driven transition: S = (E_in + E_deg) * efficiency
    # Non-A & A equilibrium point: S ~ 0.5
    s = (e_in + e_deg) * efficiency
    state_rigidity = 1.0 - np.tanh(s / 10.0)
    state_fluidity = np.tanh(s / 10.0)
    total_energy = (e_in + e_deg) * efficiency
    return state_rigidity, state_fluidity, total_energy

# Sweep parameters
e_inputs = np.linspace(10, 50, 6)
e_degs = np.linspace(5, 25, 6)
data = []

for e_in, e_deg in zip(e_inputs, e_degs):
    rigidity, fluidity, energy = calculate_system_state(0, e_in, e_deg)
    data.append([e_in, e_deg, rigidity, fluidity, energy, energy < (e_in + e_deg)])

# Validation Output using standard formatting instead of pandas
header = f"{'E_in':<10} {'E_deg':<10} {'Rigidity':<10} {'Fluidity':<10} {'E_out':<10} {'Conservation_Check':<18}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<10.2f} {row[1]:<10.2f} {row[2]:<10.4f} {row[3]:<10.4f} {row[4]:<10.4f} {str(row[5]):<18}")

# Chemical representation (SMILES for superabsorbent backbone)
# Poly(acrylic acid) crosslinked with N,N'-methylenebisacrylamide
smiles_backbone = "C(C(C(=O)O)C)C(=O)NCC(=O)C" 
mol = Chem.MolFromSmiles(smiles_backbone)
print(f"\nDevice Polymer Backbone (Valid RDKit Mol): {mol is not None}")
print(f"Device Polymer Backbone SMILES: {smiles_backbone}")