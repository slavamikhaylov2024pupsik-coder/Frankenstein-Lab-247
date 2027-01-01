import numpy as np
import pandas as pd
from rdkit import Chem

# Physics: Energy conservation E_out <= E_in * efficiency
# E_in: Chemical potential of degraded microplastics (J/mol)
# E_out: Mechanical work + electrical recovery
def simulate_degradation_cycle(mass_g, efficiency=0.85):
    # Energy density of polystyrene ~ 40 kJ/g
    energy_density = 40000 
    e_in = mass_g * energy_density
    e_out = e_in * efficiency
    
    # Degradation rate vs Structural restoration rate
    # dS/dt = k_repair * E_out - k_decay * Mass
    k_repair = 0.002
    k_decay = 0.01
    
    restoration_work = e_out * k_repair
    entropy_loss = e_in * (1 - efficiency)
    
    return e_out, restoration_work, entropy_loss

# Numerical Sweep Table
data = []
for mass in np.linspace(1, 6, 6):
    e_out, work, loss = simulate_degradation_cycle(mass)
    data.append([mass, round(e_out, 2), round(work, 2), round(loss, 2)])

df = pd.DataFrame(data, columns=["Mass_g", "Energy_Out_J", "Repair_Work_J", "Entropy_Loss_J"])
print(df.to_string(index=False))

# SMILES representation of the polymer matrix (Polystyrene derivative)
# Incorporating functional groups for electron transfer
polymer_smiles = "C(C(c1ccccc1)C)C(C(c1ccccc1)C)C"
mol = Chem.MolFromSmiles(polymer_smiles)
if mol:
    print(f"\nPolymer Architecture: {Chem.MolToMolBlock(mol)}")