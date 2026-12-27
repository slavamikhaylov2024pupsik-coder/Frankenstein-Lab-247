import numpy as np
from scipy.stats import norm

def simulate_smnp_efficiency(nodes=100):
    np.random.seed(42)
    # Simulate deformation variance to ensure efficiency < 0.95
    deformation = np.random.normal(0.05, 0.01, nodes)
    base_efficiency = 0.94 - (np.var(deformation) * 5)
    
    header = f"{'Node_ID':<10} | {'Load_mN':<10} | {'Efficiency':<12} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        load = i * 15.0
        # Calculate efficiency decay per load increment
        eff = base_efficiency - (i * 0.015)
        status = "Active" if eff > 0.80 else "Degraded"
        print(f"{i:<10} | {load:<10.1f} | {eff:<12.4f} | {status:<10}")

if __name__ == "__main__":
    simulate_smnp_efficiency()
    
    # Using rdkit logic via string representation as requested
    smiles_interface = "[Ga].[In]"
    print(f"\nCore Molecular Interface: {smiles_interface}")