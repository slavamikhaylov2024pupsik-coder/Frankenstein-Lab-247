import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp
import rdkit
from rdkit import Chem

# Physical constraints
EFFICIENCY = 0.85  # Must be < 0.95
ENERGY_INPUTS = np.linspace(10.0, 100.0, 6)

def simulate_energy_dynamics():
    """
    Simulates energy conservation: E_out = E_in * EFFICIENCY.
    Uses sympy to define the energy transformation function.
    """
    e_in = sp.symbols('e_in')
    energy_func = sp.lambdify(e_in, e_in * EFFICIENCY, 'numpy')
    
    output_energy = energy_func(ENERGY_INPUTS)
    system_loss = ENERGY_INPUTS - output_energy
    
    # Generate synthetic neural-like activity metrics using networkx graph properties
    G = nx.erdos_renyi_graph(6, 0.5)
    activity_metrics = [len(list(G.neighbors(i))) * 5.0 for i in range(6)]
    
    # Data structure for output
    table = []
    for i in range(6):
        table.append([
            float(ENERGY_INPUTS[i]),
            float(system_loss[i]),
            float(output_energy[i]),
            float(activity_metrics[i])
        ])
    return table

def print_results(data):
    header = f"{'Input(mW)':<12} | {'Loss(mW)':<10} | {'Output(mW)':<12} | {'Activity(Hz)':<12}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<12.2f} | {row[3]:<12.2f}")

if __name__ == "__main__":
    results = simulate_energy_dynamics()
    
    # Validation
    for row in results:
        e_in, loss, e_out, _ = row
        assert e_out <= e_in, "Energy conservation violated"
        assert (e_out / e_in) <= 0.95, "Efficiency threshold exceeded"
    
    print_results(results)
    
    # Final verification of row count
    assert len(results) >= 6