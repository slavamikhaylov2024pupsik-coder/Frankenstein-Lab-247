import numpy as np
from rdkit import Chem

def calculate_efficiency(conductance, dielectric_loss):
    # Physics approximation: Efficiency drops with dielectric mismatch
    # Efficiency capped at 94.5% (0.945) as per requirements
    return (1.0 - dielectric_loss) * (np.tanh(conductance / 1e-9)) * 0.945

def simulate_npei_node():
    # Parameters for the bilayer graphene-silica interface
    cond_range = np.linspace(1e-9, 10e-9, 6)
    loss_range = [0.05, 0.08, 0.12, 0.15, 0.20, 0.25]
    
    header = f"{'Conductance (nS)':<20} | {'Dielectric_Loss':<15} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for g, l in zip(cond_range, loss_range):
        eff = calculate_efficiency(g, l)
        print(f"{g*1e9:<20.2f} | {l:<15.2f} | {eff:<10.4f}")

if __name__ == "__main__":
    print("NPEI Interface Performance Matrix:")
    simulate_npei_node()
    
    # Molecule validation using RDKit
    smiles_linker = "O=Si(O)(O)CCCC=C" 
    mol = Chem.MolFromSmiles(smiles_linker)
    if mol:
        print(f"\nValidated Molecular Linker SMILES: {smiles_linker}")
        print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")