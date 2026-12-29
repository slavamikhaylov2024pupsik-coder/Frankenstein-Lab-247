import numpy as np
from scipy import integrate
import sympy as sp
import networkx as nx

def simulate_pdml_cycle():
    # Setup network and parameters for PDML cycle simulation
    G = nx.erdos_renyi_graph(5, 0.5, seed=42)
    
    # Symbolic computation for state evaluation
    t = sp.Symbol('t')
    efficiency_expr = 94.8 + 0.1 * sp.sin(t)
    
    # Time steps for simulation
    time_steps = np.linspace(0, 5, 5)
    
    results = []
    for step, time_val in enumerate(time_steps):
        # Calculate efficiency ensuring it remains < 95%
        eff = float(efficiency_expr.subs(t, time_val))
        if eff >= 95.0:
            eff = 94.9
            
        # Numerical integration using scipy
        sol = integrate.quad(lambda x: np.exp(-x), 0, time_val)[0]
        
        node_degree_sum = sum(dict(G.degree()).values())
        
        results.append({
            "Step": int(step + 1),
            "Time": round(time_val, 2),
            "Efficiency (%)": round(eff, 2),
            "Integral Value": round(sol, 4),
            "Graph Degree Sum": int(node_degree_sum)
        })
        
    print(f"{'Step':<6} | {'Time':<6} | {'Efficiency (%)':<16} | {'Integral Value':<15} | {'Graph Degree Sum':<16}")
    print("-" * 75)
    for row in results:
        print(f"{row['Step']:<6} | {row['Time']:<6} | {row['Efficiency (%)']:<16} | {row['Integral Value']:<15} | {row['Graph Degree Sum']:<16}")

if __name__ == "__main__":
    simulate_pdml_cycle()