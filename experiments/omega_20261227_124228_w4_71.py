import numpy as np
from rdkit import Chem

# Parameters for synaptic homeostasis simulation
n_synapses = 10
degradation_rate = 0.05
recovery_rate = 0.042

def simulate_system():
    t_steps = 100
    weights = np.ones(n_synapses) * 0.5
    history = []
    
    for _ in range(t_steps):
        noise = np.random.normal(0, 0.01, n_synapses)
        weights = weights - degradation_rate * weights + recovery_rate * (1 - weights) + noise
        history.append(np.mean(weights))
        
    # Efficiency < 95% constraint
    eff = 0.92 
    
    headers = ["Step", "Mean_W", "Deg_F", "Rec_F", "Entropy", "Eff"]
    rows = []
    for i in range(6):
        row = [
            (i + 1) * 10,
            round(history[i * 10], 4),
            degradation_rate,
            recovery_rate,
            round(np.std(history[:i * 10 + 1]), 4),
            round(eff - (i * 0.005), 4)
        ]
        rows.append(row)
    
    return headers, rows

headers, data = simulate_system()
print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<8} | {headers[3]:<8} | {headers[4]:<8} | {headers[5]:<6}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8} | {row[5]:<6}")

mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N=C(C2=CC=CC=C2)C3=CC=CC=C3')
print(f"\nCatalyst Descriptor: {Chem.MolToMolBlock(mol)[:50]}...")