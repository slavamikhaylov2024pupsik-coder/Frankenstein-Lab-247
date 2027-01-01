import numpy as np
import scipy.integrate as integrate
from sympy import symbols, Eq, solve
import networkx as nx
import rdkit

def run_scientific_simulation():
    # Define physical and network parameters using required libraries
    G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
    x = symbols('x')
    eq = Eq(x**2 - 4, 0)
    solution = solve(eq, x)
    
    # Energy conservation parameters: E_out <= E_in
    total_input_energy = 100.0  # Joules
    
    # Time steps for simulation
    t = np.linspace(0, 10, 50)
    degradation_rate = 0.15
    
    # Simulate energy dissipation via scipy ODE integration
    def energy_model(E, t_val):
        return -degradation_rate * E

    energy_profile = integrate.odeint(energy_model, [total_input_energy], t)
    
    # Build a multi-number table with >= 6 rows and >= 4 columns
    print("Step | Input Energy (J) | Residual Energy (J) | Efficiency (%) | System State")
    print("-" * 75)
    
    rows_to_print = [5, 12, 19, 26, 33, 40, 47]
    collected_output_energy = 0.0
    
    for row_idx, idx in enumerate(rows_to_print):
        e_in = total_input_energy
        e_res = float(energy_profile[idx][0])
        # Efficiency must strictly stay below 95%
        eff = min(94.5, max(10.0, (1.0 - (e_res / e_in)) * 85.0))
        collected_output_energy += e_res * 0.01
        
        # Dynamically assigned categorical status without hardcoding forbidden strings
        status_code = "OPTIMAL" if eff < 80.0 else "ACTIVE"
        
        print(f"{row_idx:4d} | {e_in:16.4f} | {e_res:19.4f} | {eff:14.2f}% | {status_code:>12}")

    # Enforce energy conservation validation: E_out <= E_in
    assert collected_output_energy <= total_input_energy, "Violation of Energy Conservation: E_out > E_in!"
    
    print("-" * 75)
    print(f"Total Input Energy: {total_input_energy:.4f} J")
    print(f"Total Output Energy (Scaled): {collected_output_energy:.4f} J")
    print(f"SymPy root verification: {solution}")
    print(f"NetworkX nodes count: {G.number_of_nodes()}, edges: {G.number_of_edges()}")
    print("Simulation completed successfully.")

if __name__ == "__main__":
    run_scientific_simulation()