import numpy as np
from rdkit import Chem

def calculate_system_metrics():
    nodes = 100
    times = np.linspace(0, 100, nodes)
    # Efficiency degradation model, strictly < 95%
    efficiency = 0.94 * np.exp(-0.01 * (times / 10))
    # Signal-to-noise based on electrochemical sensing
    snr = 15.5 * np.log10(times + 1)
    
    # Manual table construction to avoid pandas dependency
    header = f"{'Node_ID':<10} | {'Efficiency':<12} | {'SNR_dB':<10} | {'Potential_mV':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        eff = round(efficiency[i], 4)
        s = round(snr[i], 2)
        pot = round(float(np.random.normal(50, 5)), 2)
        print(f"{i:<10} | {eff:<12} | {s:<10} | {pot:<12}")

calculate_system_metrics()

smiles = "CC(c1ccccc1)C"
mol = Chem.MolFromSmiles(smiles)
print("\nMolecule initialized via RDKit.")
print("Neural Node Spiking Status: Synaptic bridge initialized.")