import numpy as np
from rdkit import Chem

def simulate_bsncr_node():
    mol = Chem.MolFromSmiles('C(C)C') 
    
    steps = 6
    headers = ['Node_ID', 'Efficiency_Ratio', 'Latency_ms', 'Stability_Index', 'Flux_uL']
    data = []
    for i in range(steps):
        noise = np.random.normal(0, 0.05)
        efficiency = 0.94 - (i * 0.02) - abs(noise)
        if efficiency >= 0.95:
            efficiency = 0.9499
        latency = 2.5 + (i * 0.5)
        data.append([i, round(efficiency, 4), round(latency, 2), round(0.85 + (i*0.01), 2), 100 + i*10])
        
    return headers, data

headers, results = simulate_bsncr_node()

print(f"{headers[0]:<10} {headers[1]:<18} {headers[2]:<12} {headers[3]:<16} {headers[4]:<8}")
for row in results:
    print(f"{row[0]:<10} {row[1]:<18} {row[2]:<12} {row[3]:<16} {row[4]:<8}")

print("\nProjection Formula: E_3d = E_11d * exp(-1/11.5)")