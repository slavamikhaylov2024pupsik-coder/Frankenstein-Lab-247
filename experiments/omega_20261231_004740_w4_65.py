import numpy as np
from scipy import constants
from rdkit import Chem

def simulate_ferron_processor(temp_k, field_strength):
    EFFICIENCY = 0.92 
    E_in = (constants.k * temp_k) + (0.5 * field_strength**2)
    E_out = E_in * EFFICIENCY
    return E_in, E_out

print(f"{'Temp(K)':<10} | {'Field(T)':<10} | {'E_in(J)':<15} | {'E_out(J)':<15}")
print("-" * 60)

for t in [300, 320, 340, 360, 380, 400]:
    f = 2.5 
    e_in, e_out = simulate_ferron_processor(t, f)
    print(f"{t:<10} | {f:<10} | {e_in:<15.4e} | {e_out:<15.4e}")

smiles_ligand = "[Fe+2].[Fe+3].[S-2].C1=C(O)C=CC=C1"
mol = Chem.MolFromSmiles(smiles_ligand)
if mol:
    mol_block = Chem.MolToMolBlock(mol)
    print("\nValidated Ligand Topology:")
    print(mol_block[:150])