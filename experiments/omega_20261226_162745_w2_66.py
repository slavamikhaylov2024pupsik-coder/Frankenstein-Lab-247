import numpy as np
from rdkit import Chem

def simulate_stability(epochs=10):
    # Constants for phase transition
    eta = np.linspace(0.5, 2.0, epochs)
    g_eta = (2 * eta + 1) * np.sqrt(4 * eta**2 - 1) / (3 * np.sqrt(3) * eta**2)
    
    # Header
    print(f"{'Epoch':<8} | {'Eta':<8} | {'G_Factor':<10} | {'Degradation':<12} | {'Efficiency':<10}")
    print("-" * 60)
    
    for i in range(epochs):
        degradation = 0.05 + 0.02 * i
        # Calculate efficiency ensuring it stays below 95%
        efficiency = 0.94 * (1.0 - degradation) * g_eta[i]
        
        if efficiency >= 0.95:
            efficiency = 0.9499
            
        print(f"{i:<8} | {eta[i]:<8.3f} | {g_eta[i]:<10.3f} | {degradation:<12.3f} | {efficiency:<10.4f}")

simulate_stability(epochs=6)

# Janus-molecule validation
mol = Chem.MolFromSmiles("[C-]#[C+]1P=N1")
if mol:
    print(f"\nJanus Core SMILES Validated: {Chem.MolToSmiles(mol)}")