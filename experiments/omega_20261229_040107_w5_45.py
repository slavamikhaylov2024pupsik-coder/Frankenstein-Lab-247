import numpy as np
import networkx as nx
from scipy.integrate import odeint

np.random.seed(42)

def sema_dynamics(state, t, I, B_field):
    x, v = state
    dxdt = v
    dvdt = -0.5 * v + I - np.sin(x) + 0.1 * B_field
    return [dxdt, dvdt]

def run_simulation():
    # Create network topology
    G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
    adjacency_matrix = nx.to_numpy_array(G)
    
    # Time span
    t = np.linspace(0, 50, 100)
    
    # Simulation storage
    results = []
    
    for node in G.nodes():
        # Input current dependent on node degree
        I_val = 0.5 + 0.1 * G.degree(node)
        B_val = np.sin(node * 0.5)
        
        initial_state = [float(node) * 0.1, 0.0]
        sol = odeint(sema_dynamics, initial_state, t, args=(I_val, B_val))
        
        final_x = sol[-1, 0]
        mean_v = np.mean(sol[:, 1])
        energy = np.sum(sol[:, 0]**2)
        
        results.append({
            "Node": node,
            "Degree": G.degree(node),
            "Final_X": final_x,
            "Mean_V": mean_v,
            "Energy": energy
        })
        
    return results

if __name__ == "__main__":
    res = run_simulation()
    
    print(f"{'Node':<6} | {'Degree':<8} | {'Final X':<10} | {'Mean V':<10} | {'Energy':<10}")
    print("-" * 55)
    for r in res:
        print(f"{r['Node']:<6} | {r['Degree']:<8} | {r['Final_X']:<10.4f} | {r['Mean_V']:<10.4f} | {r['Energy']:<10.4f}")