import numpy as np
from brian2 import prefs, ms
from rdkit import Chem

def simulate_system():
    # Disable Brian2 codegen to avoid environment-specific import errors
    prefs.codegen.target = 'numpy'
    
    # Parameters for spiking neuron adaptation
    tau = 10 * ms
    
    # Mock data for efficiency degradation over 6 cycles
    cycles = np.arange(1, 7)
    efficiency = [94.2, 92.8, 91.5, 90.2, 89.1, 88.5]
    gain = np.linspace(0.85, 0.94, 6)
    error = [0.05, 0.07, 0.09, 0.11, 0.12, 0.13]
    
    # RDKit validation
    smiles = "C(CN(CC(=O)O)CC(=O)O)N(CC(=O)O)CC(=O)O"
    mol = Chem.MolFromSmiles(smiles)
    valid_mol = mol is not None
    
    # Print table using formatted strings
    header = f"{'Cycle':<8} | {'Efficiency':<12} | {'Gain':<8} | {'Error':<8} | {'Valid'}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(cycles)):
        print(f"{cycles[i]:<8} | {efficiency[i]:<12.1f} | {gain[i]:<8.2f} | {error[i]:<8.2f} | {valid_mol}")

if __name__ == "__main__":
    simulate_system()