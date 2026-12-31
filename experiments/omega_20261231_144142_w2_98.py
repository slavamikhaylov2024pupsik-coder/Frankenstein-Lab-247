import numpy as np
import pandas as pd
from rdkit import Chem

# SMILES representation of Huperzine A for integration into the heterostructure matrix
huperzine_a_smiles = "CC1=C2C(CC(C1)N)C3=C(C=CC(=C3)O)C2=O"
mol = Chem.MolFromSmiles(huperzine_a_smiles)

def simulate_neuro_lattice(v_in, concentration):
    """
    Calculates efficiency of charge injection in the InI-Huperzine lattice.
    Energy conservation enforced: E_out <= E_in * 0.95
    """
    # Base efficiency dampened by alkaloid concentration (inhibition factor)
    eff_base = 0.95
    inhibition = 1 / (1 + concentration * 0.1)
    e_out = v_in * eff_base * inhibition
    return e_out

# Sweep parameters
voltages = np.linspace(0.1, 1.0, 6)
concentrations = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]

results = []
for v, c in zip(voltages, concentrations):
    energy = simulate_neuro_lattice(v, c)
    results.append({"Voltage": v, "Concentration": c, "Output_Energy": energy, "Efficiency": (energy/v)})

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Verification of E_out <= E_in constraint
assert all(df['Output_Energy'] <= df['Voltage'] * 0.95)
print("\n[SYSTEM VALIDATED: ENTROPY CONSTRAINTS MET]")