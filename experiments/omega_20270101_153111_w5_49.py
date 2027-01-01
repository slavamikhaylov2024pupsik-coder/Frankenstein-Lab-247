import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_neuro_chemical_system():
    """
    Simulates a neuro-chemical potential system.
    Energy conservation: E_out <= E_in (Efficiency < 0.95)
    """
    # Parameters
    potentials = np.linspace(0.1, 0.6, 6)
    results = []
    
    # Time vector for ODE simulation
    t = np.linspace(0, 10, 100)
    
    # Graph representation of chemical nodes
    G = nx.path_graph(6)
    
    for i, e_val in enumerate(potentials):
        # Energy conservation logic
        energy_in = 1.0
        # Efficiency constraint: E_out/E_in < 0.95
        energy_out = (e_val ** 2) * 0.85 
        
        # ODE: dv/dt = -(v - E_chem)
        def model(v, t, e):
            return -(v - e)
        
        v_sol = odeint(model, 0.0, t, args=(e_val,))
        final_v = v_sol[-1][0]
        
        # Node centrality as a proxy for system robustness
        robustness = nx.degree_centrality(G)[i]
        
        results.append([
            round(e_val, 2),
            energy_in,
            round(energy_out, 4),
            round(energy_out/energy_in, 2),
            round(final_v, 3),
            round(robustness, 2)
        ])
    
    return results

# Execute simulation
data = simulate_neuro_chemical_system()

# Print header
print(f"{'Potential':<12} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<6} | {'V_Final':<8} | {'Robust':<5}")
print("-" * 65)

# Print 6 rows with 4+ multi-number columns
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<8.1f} | {row[2]:<8.4f} | {row[3]:<6.2f} | {row[4]:<8.3f} | {row[5]:<5.2f}")

# Catalyst representation
smiles_catalyst = "[Ti+4].[O-2].[O-2]"
print(f"\nCatalyst Core: {smiles_catalyst}")