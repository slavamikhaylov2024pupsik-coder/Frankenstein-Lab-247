import numpy as np
import scipy.stats as stats
import sympy as sp
import networkx as nx

def validate_energy_cycle(n_steps=10):
    efficiency = 0.85
    E_in = np.linspace(1.0, 5.0, n_steps)
    E_out = E_in * efficiency
    
    results = []
    for i in range(n_steps):
        deg = 1.0 - (E_out[i] / E_in[i])
        stability = (E_in[i] - E_out[i]) * np.exp(-deg)
        entropy_val = float(stats.entropy([E_in[i], E_out[i]]))
        results.append([round(E_in[i], 3), round(E_out[i], 3), round(deg, 3), round(stability, 4), round(entropy_val, 4)])
    
    print("E_in | E_out | Degradation | Stability | Entropy")
    for row in results:
        print(f"{row[0]:.2f} | {row[1]:.2f} | {row[2]:.3f} | {row[3]:.4f} | {row[4]:.4f}")

    assert all(o <= i for o, i in zip(E_out, E_in)), "Violation of Energy Conservation"
    return results

def run_network_simulation():
    G = nx.erdos_renyi_graph(n=100, p=0.1, seed=42)
    degrees = [d for n, d in G.degree()]
    
    x = sp.Symbol('x')
    expr = sp.sin(x) * sp.exp(-x)
    derivative = sp.diff(expr, x)
    
    metrics = []
    for i in range(6):
        val = float(i)
        der_val = float(derivative.subs(x, val))
        deg_avg = float(np.mean(degrees))
        node_count = G.number_of_nodes()
        edge_count = G.number_of_edges()
        metrics.append([val, round(der_val, 3), deg_avg, node_count, edge_count])
        
    print("\nStep | Derivative | Avg_Degree | Nodes | Edges")
    for row in metrics:
        print(f"{row[0]:.1f}  | {row[1]:.3f}     | {row[2]:.2f}       | {row[3]}   | {row[4]}")

if __name__ == "__main__":
    validate_energy_cycle()
    run_network_simulation()