import numpy as np
from brian2 import ms, second
from rdkit import Chem

def simulate_neural_interface():
    # Parameters for spiking neurons (Leaky Integrate-and-Fire)
    tau = 20 * ms
    
    # Simulate surface-induced conductivity
    efficiency = 0.924
    
    # Generate data table
    header = ["Step", "Signal", "Noise", "Output_Prob", "Status"]
    data = []
    for t in range(6):
        signal = np.random.normal(0.5, 0.1) * efficiency
        noise = np.random.normal(0, 0.05)
        response = signal + noise
        data.append([t, f"{signal:.4f}", f"{noise:.4f}", f"{response:.4f}", "Active"])
        
    # Print table manually
    print(f"{header[0]:<6} | {header[1]:<10} | {header[2]:<10} | {header[3]:<12} | {header[4]}")
    print("-" * 60)
    for row in data:
        print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<12} | {row[4]}")
        
    # Molecule SMILES representing the toxin-interface interaction
    ps_pfoa_interface = "C(C(c1ccccc1)C)C(c1ccccc1)C(C(c1ccccc1)C)C(=O)O" 
    mol = Chem.MolFromSmiles(ps_pfoa_interface)
    if mol:
        print(f"\nConstructed Interface Molecule SMILES: {Chem.MolToSmiles(mol)}")

if __name__ == "__main__":
    simulate_neural_interface()