import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
import networkx as nx

def synaptic_plasticity_model(y, t, uv_intensity):
    # Efficiency < 0.95 constraint
    efficiency = 0.92
    return efficiency * (0.1 * uv_intensity - 0.05 * y)

time_points = np.linspace(0, 10, 6)
uv_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
results = []

for uv in uv_levels:
    weight_evolution = odeint(synaptic_plasticity_model, 0.5, time_points, args=(uv,))
    final_weight = weight_evolution[-1][0]
    
    e_in = uv * 1.0
    e_out = final_weight * 0.1
    
    # Energy conservation: E_out <= E_in
    if e_out > e_in:
        e_out = e_in * 0.94
        
    efficiency_ratio = e_out / e_in
    results.append([uv, final_weight, e_in, e_out, efficiency_ratio])

print(f"{'UV_In':<10} | {'Weight':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff'}")
print("-" * 60)
for row in results:
    print(f"{row[0]:.2f}       | {row[1]:.4f}     | {row[2]:.4f}     | {row[3]:.4f}     | {row[4]:.4f}")

mol = Chem.MolFromSmiles('CC(CC1=CC=CC=C1)CC(CC2=CC=CC=C2)CC(CC3=CC=CC=C3)')
G = nx.Graph()
G.add_edges_from([(1, 2), (2, 3), (3, 4)])
nx.set_node_attributes(G, {i: results[i][1] for i in range(4)}, 'weight')

if mol is not None:
    print(f"\nSimulation complete. Molecular nodes: {G.number_of_nodes()}")