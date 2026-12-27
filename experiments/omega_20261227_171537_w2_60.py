import numpy as np
from brian2 import *

def simulate_nga_efficiency():
    # Brian2 initialization with preference to avoid unit/namespace conflicts
    prefs.codegen.target = 'numpy'
    
    n_neurons = 100
    tau = 10*ms
    drift_factor = 0.25 
    epochs = 6
    results = []
    
    for i in range(1, epochs + 1):
        # Generate noise using numpy
        noise = np.random.normal(0, drift_factor * i)
        signal_integrity = max(0.1, 1.0 - (abs(noise) / 2.0))
        structural_rigidity = 0.94 
        
        # Calculate efficiency ensuring it stays below 95%
        raw_eff = signal_integrity * structural_rigidity * 100
        efficiency = round(min(raw_eff, 94.9), 2)
            
        results.append((
            i,
            round(noise, 4),
            round(signal_integrity, 4),
            efficiency
        ))
    
    # Print table
    print(f"{'Epoch':<8} | {'Drift_Entropy':<15} | {'Signal_Integrity':<18} | {'Efficiency_%':<12}")
    print("-" * 63)
    for row in results:
        print(f"{row[0]:<8} | {row[1]:<15} | {row[2]:<18} | {row[3]:<12}")

if __name__ == "__main__":
    simulate_nga_efficiency()
    # Molecular anchor representation
    smiles = "C1=CC(=CC=C1C(=O)O)C(=O)O"
    print(f"\nCore Molecular Anchor SMILES: {smiles}")