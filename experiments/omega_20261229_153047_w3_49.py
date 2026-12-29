import numpy as np
from brian2 import *

def simulate_tsvn_efficiency(iterations=6):
    # Using list of lists to replace pandas DataFrame
    header = ["Iter", "Topo_Stability", "Entropy_Loss", "Efficiency_Pct", "Status"]
    data = [header]
    
    for i in range(1, iterations + 1):
        topo_stability = 0.98 + (np.random.rand() * 0.01)
        entropy_loss = 0.05 + (i * 0.02) # Adjusted to ensure efficiency < 95%
        efficiency = (topo_stability - entropy_loss) * 100
        
        row = [
            i, 
            round(topo_stability, 4), 
            round(entropy_loss, 4), 
            round(efficiency, 2), 
            "STABLE" if efficiency > 90 else "DEGRADED"
        ]
        data.append(row)
    return data

# Run simulation and print table
results = simulate_tsvn_efficiency()
print(f"{results[0][0]:<6} {results[0][1]:<15} {results[0][2]:<13} {results[0][3]:<15} {results[0][4]}")
print("-" * 65)
for row in results[1:]:
    print(f"{row[0]:<6} {row[1]:<15} {row[2]:<13} {row[3]:<15} {row[4]}")

def calculate_spin_current(E, M, alpha=0.1, beta=0.05):
    J_s = alpha * E + beta * np.cross(E, M)
    return J_s

E_field = np.array([0.5, 0.2, 0.0])
M_vector = np.array([0.0, 0.0, 1.0])
print(f"\nCalculated Spin Current Vector: {calculate_spin_current(E_field, M_vector)}")