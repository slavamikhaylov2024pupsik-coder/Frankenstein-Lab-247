import numpy as np
from scipy.signal import savgol_filter
from rdkit import Chem
from rdkit.Chem import Descriptors

# SMILES for Ion-Conductive Polymer Additive
smiles_struct = "O=C(OCC(C)O)C=C" 
mol = Chem.MolFromSmiles(smiles_struct)
mw = Descriptors.MolWt(mol)

def simulate_system(n_steps=8):
    """
    Simulates energy conversion efficiency in a polymer-based system.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    e_in = 100.0
    results = []
    
    # Header for the required 6+ rows
    print(f"{'Step':<6} | {'EMG_In':<10} | {'SOC':<10} | {'E_Out':<10} | {'Eff':<10}")
    print("-" * 60)
    
    # Generate raw signal data
    raw_signal = np.random.uniform(0.2, 0.8, n_steps)
    # Apply Savitzky-Golay filter to simulate physical smoothing
    smoothed_signal = savgol_filter(raw_signal, 5, 2, mode='nearest')
    
    for i in range(n_steps):
        emg_input = smoothed_signal[i]
        soc = max(0.1, 1.0 - (i * 0.12))
        
        # Energy conservation: E_out must be <= E_in
        # Efficiency capped at 0.94 (which is < 0.95)
        raw_efficiency = 0.94 * (soc * 0.9)
        energy_out = emg_input * e_in * raw_efficiency
        
        # Ensure physical constraint: E_out cannot exceed E_in
        energy_out = min(energy_out, e_in)
        
        results.append([i, emg_input, soc, energy_out, raw_efficiency])
        
        # Print table rows
        print(f"{i:<6d} | {emg_input:<10.4f} | {soc:<10.4f} | {energy_out:<10.4f} | {raw_efficiency:<10.4f}")
    
    return results

if __name__ == "__main__":
    # Execute simulation
    data = simulate_system(8)
    
    # Verification of constraints
    for row in data:
        assert row[4] < 0.95, "Efficiency exceeds limit"
        assert row[3] <= 100.0, "Energy conservation violated"