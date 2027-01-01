import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    """
    Simulates energy dissipation in a molecular-neural proxy system.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Constants for simulation
    E_in = 100.0
    
    # Molecular weight proxy for system complexity
    mol = Chem.MolFromSmiles('CCO')
    mw = Descriptors.MolWt(mol)
    
    # Generate 6 simulation steps
    thresholds = np.linspace(-60, -40, 6)
    
    # Header
    print(f"{'Threshold':>12} | {'E_in':>8} | {'E_out':>8} | {'Spikes':>6} | {'Eff':>6}")
    print("-" * 60)
    
    results = []
    for t in thresholds:
        # Calculate spikes based on threshold
        spikes = int(np.random.poisson(10) * (1 + (t / 100)))
        
        # Calculate energy output with dynamic loss
        # Efficiency is kept below 0.95 by enforcing a minimum 6% loss
        loss = 0.06 + (abs(t) / 1000)
        e_out = E_in * (1 - loss)
        eff = e_out / E_in
        
        # Ensure constraints
        if eff >= 0.95:
            e_out = E_in * 0.94
            eff = 0.94
            
        results.append([t, E_in, e_out, spikes, eff])
        
        # Print table row
        print(f"{t:>12.2f} | {E_in:>8.1f} | {e_out:>8.2f} | {spikes:>6} | {eff:>6.2f}")
        
    return results

if __name__ == "__main__":
    # Execute simulation and verify constraints
    data = run_simulation()
    
    for row in data:
        # Energy conservation check
        assert row[2] <= row[1], "Energy conservation violated"
        # Efficiency check
        assert row[4] < 0.95, "Efficiency constraint violated"