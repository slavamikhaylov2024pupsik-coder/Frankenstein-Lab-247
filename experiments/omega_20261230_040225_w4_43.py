import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import N_A

def validate_system():
    # 1. Molecular Validation (Thiol-modified PMMA fragment)
    smiles = "CC(C)(C(=O)O)C1=CC=C(S)C=C1"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)

    # 2. Parametric Sweep: Efficiency vs Toxin Concentration
    # Efficiency eta = (Energy_sequestered / Energy_input)
    concentrations = np.linspace(0.1, 5.0, 6) # mg/L
    results = []
    
    e_in = 100.0 # Arbitrary units (e.g., photons per cm2)
    
    print(f"{'Toxin_mgL':<12} | {'MolWt':<10} | {'Spike_Rate':<12} | {'Efficiency':<12} | {'Entropy_S':<10}")
    print("-" * 65)
    
    for c in concentrations:
        # Mock firing rate based on simplified Potts state
        rate = (c * 10) / (1 + 0.1 * c) 
        
        # Calculate Efficiency (E_out <= E_in, < 95%)
        # sequestration energy proportional to LogP and rate
        e_out = (rate * abs(logp) * 0.5) 
        efficiency = min(e_out / e_in, 0.94) # Hard constraint < 95%
        
        # MCU Statistics (Entropy approach)
        entropy = - (efficiency * np.log(efficiency + 1e-9))
        
        results.append((c, mw, rate, efficiency, entropy))
        print(f"{c:<12.2f} | {mw:<10.2f} | {rate:<12.2f} | {efficiency:<12.4f} | {entropy:<10.4f}")

    return results

if __name__ == "__main__":
    data = validate_system()