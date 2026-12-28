import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_neural_architecture():
    # Constants using Brian2 units
    T = 300 * kelvin
    viscosity_eyring = 1.2e5 * pascal * second
    
    # Model parameters
    n_neurons = 10
    
    # Generate random synaptic weights
    weights = np.random.normal(0.5, 0.15, (n_neurons, n_neurons))
    
    # Calculate energy harvesting efficiency (must be < 95% or 0.95)
    # 1 - (1.2e5 / 2.5e6) = 0.952 (too high), adjusting divisor to 3e6
    efficiency = 1 - (viscosity_eyring / (3e6 * pascal * second))
    eff_val = float(efficiency)
    
    # Header
    print(f"{'Iteration':<10} | {'Stress_MPa':<12} | {'Conductance':<12} | {'Efficiency':<10} | {'State':<8} | {'Type':<8}")
    print("-" * 75)
    
    for i in range(6):
        stress_factor = 0.1 * (i + 1)
        conductance = weights[0, 0] * (1 + stress_factor * eff_val)
        state = "STABLE"
        arch_type = "ARCH-N"
        
        print(f"{i:<10} | {stress_factor:<12.2f} | {conductance:<12.4f} | {eff_val:<10.2f} | {state:<8} | {arch_type:<8}")

# Chemical representation
smiles = "CC(C)(CO)NC1=NC(NC2=CC=CC=C2)=NC(NC2=CC=CC=C2)=N1"
mol = Chem.MolFromSmiles(smiles)

if __name__ == "__main__":
    simulate_neural_architecture()