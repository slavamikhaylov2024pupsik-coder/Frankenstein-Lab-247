import numpy as np
import scipy.stats as stats
import networkx as nx

# Physical constants and parameters for the Entropic Oscillator
# Efficiency is constrained < 0.95
EFFICIENCY = 0.88
# Energy input in Joules per cycle
input_energies = np.linspace(100, 1000, 10)

def calculate_system_dynamics(e_in, eff):
    """
    Simulates the energy conservation cycle.
    E_out must satisfy E_out <= E_in * eff
    """
    # Degenerative entropy penalty (E_loss)
    entropy_penalty = 0.05 * e_in
    e_out = (e_in * eff) - entropy_penalty
    return e_out

def run_simulation():
    """
    Simulates the system and prints results using standard library formatting
    to avoid dependency on pandas.
    """
    # Header for the table
    header = f"{'Input_J':>10} | {'Entropy_Loss':>12} | {'Output_J':>10} | {'Eff_Actual':>10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for e_in in input_energies:
        e_out = calculate_system_dynamics(e_in, EFFICIENCY)
        actual_eff = e_out / e_in
        entropy_loss = 0.05 * e_in
        
        # Print row
        print(f"{e_in:>10.2f} | {entropy_loss:>12.2f} | {e_out:>10.2f} | {actual_eff:>10.3f}")
        
        results.append({
            "Input_J": e_in,
            "Output_J": e_out,
            "Efficiency_Actual": actual_eff
        })
    
    return results

if __name__ == "__main__":
    # Validation of energy conservation and constraints
    results = run_simulation()
    
    # Assertions to ensure physics compliance
    for res in results:
        assert res['Efficiency_Actual'] < 0.95, "Efficiency constraint violated"
        assert res['Output_J'] <= res['Input_J'], "Energy conservation violated"
        
    # Demonstrate usage of imported scientific library (networkx)
    # Creating a graph to represent energy flow nodes
    G = nx.Graph()
    G.add_nodes_from(range(len(input_energies)))
    print(f"\nSimulation complete. System nodes initialized: {G.number_of_nodes()}")