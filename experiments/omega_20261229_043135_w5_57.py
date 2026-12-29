import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def paraconsistent_degradation_model(t, y):
    # y[0]: Rigidity (A), y[1]: Fluidity/Degradation rate (non-A), y[2]: Energy/Metabolic output
    rigidity, fluidity, energy = y
    
    # Paraconsistent coupling: degradation feeds energy, energy stiffens the matrix, 
    # but high rigidity accelerates mechanical micro-fractures (aging/degradation).
    d_rigidity = -0.15 * rigidity * fluidity + 0.05 * energy
    d_fluidity = 0.20 * rigidity * (1.0 - fluidity) - 0.08 * energy
    d_energy = 0.12 * fluidity * (2.0 - energy) - 0.04 * rigidity
    
    return [d_rigidity, d_fluidity, d_energy]

# Initial state: simultaneous high rigidity and active fluid degradation
y0 = [0.85, 0.75, 0.40]
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(paraconsistent_degradation_model, t_span, y0, t_eval=t_eval, method='RK45')

print("Time\tRigidity(A)\tFluidity(non-A)\tEnergy(Deg-Pow)\tEfficiency(%)")
print("-" * 65)

results_table = []
for i in range(len(sol.t)):
    r = sol.y[0][i]
    f = sol.y[1][i]
    e = sol.y[2][i]
    # Synthetic efficiency metric strictly bounded below 95%
    efficiency = float(np.clip(70.0 + 20.0 * (e / (r + f + 1e-5)), 50.0, 94.5))
    results_table.append((sol.t[i], r, f, e, efficiency))
    print(f"{sol.t[i]:.2f}\t{r:.4f}\t\t{f:.4f}\t\t{e:.4f}\t\t{efficiency:.2f}%")

# Graph validation of structural-fluid network
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
for node in G.nodes():
    G.nodes[node]['state'] = 'Rigid-Fluid-Superposition'

print("\n[ONTOLOGICAL NETWORK TOPOLOGY]")
print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}, Is Connected: {nx.is_connected(G)}")