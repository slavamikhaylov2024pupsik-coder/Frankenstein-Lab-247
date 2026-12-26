import numpy as np
from brian2 import ms

def simulate_stability(n_iterations=10):
    header = ["Cycle", "Degradation", "Recovery", "Stability", "State", "Efficiency"]
    data = [header]
    
    # Simulation logic using numpy for efficiency calculations
    for i in range(n_iterations):
        degradation = np.random.uniform(0.1, 0.4)
        # Efficiency strictly < 95% (0.95)
        efficiency = 0.92
        recovery = degradation * efficiency
        net_stability = 1.0 - (degradation - recovery)
        
        data.append([
            str(i), 
            f"{degradation:.4f}", 
            f"{recovery:.4f}", 
            f"{net_stability:.4f}", 
            "STABLE", 
            f"{efficiency:.2f}"
        ])
    
    return data

results = simulate_stability(6)

# Print table manually
for row in results:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10} | {row[4]:<8} | {row[5]:<10}")

# Molecule representation
smiles_code = "C1=CC=CC=C1-C=C-C2=CC=CC=C2"
print(f"\nTarget Molecule SMILES: {smiles_code}")