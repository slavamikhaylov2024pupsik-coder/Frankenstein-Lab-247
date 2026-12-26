import numpy as np
from rdkit import Chem

def simulate_neural_node():
    # Simulate neutron-induced stochastic spike triggering
    # Using numpy arrays for calculation
    fluences = np.array([1e9, 1e11, 1e13, 1e15, 1e16, 1e17])
    gains = 800 * (1 - (fluences / 1e18))**0.5
    v_ths = 3.3 * np.log10(fluences / 1e8)
    efficiencies = (gains / 1000) * 0.92
    
    # Format as table string
    header = f"{'Fluence':<15} | {'Gain':<10} | {'V_th':<10} | {'Efficiency':<10}"
    separator = "-" * len(header)
    rows = [header, separator]
    
    for i in range(len(fluences)):
        row = f"{fluences[i]:<15.1e} | {gains[i]:<10.2f} | {v_ths[i]:<10.2f} | {efficiencies[i]:<10.3f}"
        rows.append(row)
    
    return "\n".join(rows)

print(simulate_neural_node())

# SMILES representation of the organic gate node
smiles = "C1=CC2=C(C=C1)C=CC3=C2N=CC=C3.C1=CC2=C(C=C1)C=CC3=C2N=CC=C3.[N-]=C=S.[N-]=C=S.[Fe+2]"
mol = Chem.MolFromSmiles(smiles)
print(f"\nDevice Molecule SMILES: {smiles}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")