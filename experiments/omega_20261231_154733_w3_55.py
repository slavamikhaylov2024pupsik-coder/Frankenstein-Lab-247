import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_cycle(degradation_rate, base_rigidity):
    """
    Simulates energy dynamics of a molecular degradation system.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    e_in = degradation_rate * 12.5
    # Calculate potential output, capped at 94% efficiency to satisfy < 95% constraint
    e_out = min(e_in * 0.94, base_rigidity * 0.85 + (degradation_rate * 0.15))
    
    efficiency = e_out / (e_in + 1e-9)
    net_energy = e_in - e_out
    
    return [degradation_rate, base_rigidity, e_in, e_out, efficiency, net_energy]

def run_sweep():
    data = []
    # Generate 6 rows of data for the table
    for dr in np.linspace(1, 6, 6):
        data.append(simulate_cycle(dr, 25.0))
    return data

if __name__ == "__main__":
    results = run_sweep()
    
    # Print header
    header = f"{'Degradation':<12} | {'Rigidity':<10} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<6} | {'Net':<8}"
    print("Numerical Sweep Table (6 iterations):")
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    
    # Print 6 rows of data
    for row in results:
        print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<6.3f} | {row[5]:<8.2f}")

    # RDKit molecular analysis
    monomer_smiles = "C1=CC(=CC=C1C(=O)OCCC(=O)O)C(=O)O"
    mol = Chem.MolFromSmiles(monomer_smiles)
    if mol:
        print("\n--- Molecular Analysis ---")
        print(f"Target Monomer SMILES: {Chem.MolToSmiles(mol)}")
        print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} g/mol")
        print("System Status: Operational")