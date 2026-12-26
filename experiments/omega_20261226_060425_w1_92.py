import numpy as np
import brian2

def simulate_architecture():
    # Brian2 initialization with explicit preferences to avoid import conflicts
    brian2.prefs.codegen.target = 'numpy'
    
    n_neurons = 6
    efficiency_base = 0.90
    
    entropy = np.linspace(0.1, 0.5, n_neurons)
    stability = 1.0 - entropy
    shg_efficiency = efficiency_base * (stability ** 0.5)
    is_stable = [s > 0.6 for s in stability]
    
    # Table formatting
    header = f"{'Neuron_ID':<12} | {'Entropy':<10} | {'Stability':<10} | {'SHG_Eff':<10} | {'Is_Stable':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_neurons):
        print(f"{i+1:<12} | {entropy[i]:.4f}     | {stability[i]:.4f}     | {shg_efficiency[i]:.4f}     | {is_stable[i]}")
    
    return shg_efficiency

smiles_interface = "CC1=C2[C@H](CC[C@]13CCN=C(C3)C=C)C(=O)NC2=O.FePSe3"

effs = simulate_architecture()
print(f"\nFinal Molecular Interface SMILES: {smiles_interface}")

assert np.max(effs) < 0.95, "Efficiency violates constraint (>= 95%)"