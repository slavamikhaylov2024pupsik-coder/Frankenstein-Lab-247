import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# Constants
EFFICIENCY_LIMIT = 0.95
INPUT_ENERGY = 100.0  # Joules

def calculate_degradation(frequency, intensity):
    # Simplified physics model: energy absorption by microplastics
    resonance = 1.5e6  # 1.5 MHz target
    absorption = np.exp(-((frequency - resonance)**2) / (2 * (0.1e6)**2))
    e_out = INPUT_ENERGY * intensity * absorption * 0.9
    # Enforce strict energy conservation (E_out <= E_in) and max efficiency < 95%
    max_allowed = INPUT_ENERGY * EFFICIENCY_LIMIT
    return min(e_out, max_allowed)

# Simulation Sweep
print("Freq_MHz | Intensity | Absorption | E_Out | Efficiency | State")
print("-" * 65)

frequencies = [1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7]
for f in frequencies:
    intensity = 0.8
    e_out = calculate_degradation(f * 1e6, intensity)
    efficiency = e_out / INPUT_ENERGY
    state = "ACTIVE" if efficiency > 0.5 else "IDLE"
    absorption_val = e_out / (INPUT_ENERGY * intensity * 0.9) if (INPUT_ENERGY * intensity * 0.9) > 0 else 0.0
    print(f"{f:.1f}      | {intensity:.1f}       | {absorption_val:.4f}     | {e_out:.2f}  | {efficiency:.4f}     | {state}")

# Molecule Verification (Polystyrene fragment representation)
mol = Chem.MolFromSmiles("CC(c1ccccc1)C")
if mol:
    for atom in mol.GetAtoms():
        atom.SetProp("Resonance_Factor", "Active")