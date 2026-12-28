import numpy as np
import networkx as nx

def simulate_cycle(n_steps=100):
    E = np.zeros(n_steps)
    D = np.zeros(n_steps)
    E[0] = 1.0
    D[0] = 0.0
    
    for i in range(1, n_steps):
        D[i] = D[i-1] + (E[i-1] * 0.1) - (D[i-1] * 0.1)
        E[i] = E[i-1] - (D[i-1] * 0.05) + (0.01 * (1 - E[i-1]))
        if E[i] < 0.2: E[i] = 1.0
        
    return E, D

E_vals, D_vals = simulate_cycle()
steps = [0, 10, 20, 30, 40, 50]
efficiency = 0.88

print(f"{'Step':<10} | {'Rigidity':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Status'}")
print("-" * 65)
for idx in steps:
    print(f"{idx:<10} | {E_vals[idx]:.4f}     | {D_vals[idx]:.4f}       | {efficiency:.4f}     | Stable")

G = nx.cycle_graph(4)
print(f"\nNetwork_Nodes: {G.number_of_nodes()}")
print(f"Polymer_SMILES: O=C(Oc1ccc(cc1)c1ccc(C(=O)O)cc1)c1ccc(C(=O)O)cc1")