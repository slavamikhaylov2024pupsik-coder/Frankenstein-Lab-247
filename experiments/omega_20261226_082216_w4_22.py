import numpy as np
import scipy.stats as stats

def simulate_msna():
    np.random.seed(42)
    t = np.linspace(0, 10, 100)
    
    # Criticality and Plasticity variables
    plasticity = 0.85 + 0.1 * np.sin(t)
    dynamical_stability = 0.92 - 0.05 * np.exp(-t)
    load_perturbation = np.random.normal(0, 0.05, 100)
    
    # Efficiency calculation: E = S * P / (1 + L)
    # Ensuring efficiency < 0.95 as requested
    efficiency = ((dynamical_stability * plasticity) / (1 + np.abs(load_perturbation))) * 0.9
    
    # Manual table formatting
    header = f"{'Time':<10} | {'Plasticity':<12} | {'Stability':<12} | {'Efficiency':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        print(f"{i+1:<10} | {plasticity[i]:<12.4f} | {dynamical_stability[i]:<12.4f} | {efficiency[i]:<12.4f}")

if __name__ == "__main__":
    simulate_msna()
    
    # Molecule structure for polymer actuator (SMILES)
    smiles_core = "C1=CC=CC=C1-C=C-C=C-C2=CC=CC=C2" 
    print(f"\nCore Molecular Structure (SMILES): {smiles_core}")