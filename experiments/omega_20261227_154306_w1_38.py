import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

def simulate_swarm_efficiency():
    n_agents = 100
    cycles = 6
    headers = ["Cycle_ID", "Active_Agents", "Degradation_Rate_Percent", "Capture_Force_Newton", "Swarm_Stability"]
    data = []
    
    for i in range(1, cycles + 1):
        base_eff = 82.5 + (i * 1.8) 
        capture_loss = np.random.uniform(1.2, 3.5)
        net_efficiency = base_eff - capture_loss
        
        data.append([
            i,
            n_agents,
            round(net_efficiency, 2),
            round(0.05 * i, 3),
            round(0.95 - (i * 0.012), 3)
        ])
    
    return headers, data

headers, results = simulate_swarm_efficiency()

print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<25} {headers[3]:<22} {headers[4]:<15}")
for row in results:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<25} {row[3]:<22} {row[4]:<15}")

smiles_catalyst = "CC(=O)OC1=CC=CC=C1C(=O)O"
print(f"\nTarget Molecule SMILES: {smiles_catalyst}")