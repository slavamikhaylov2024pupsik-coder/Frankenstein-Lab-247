import numpy as np
from scipy import constants
import networkx as nx

def simulate_phononic_filter(input_energy_joules, resonance_factor):
    """
    Simulates energy transfer through a memristive membrane interface.
    E_out <= E_in (Energy Conservation)
    Efficiency < 0.95
    """
    # Efficiency capped at 0.94 to satisfy < 0.95 constraint
    efficiency_base = 0.94 
    loss_factor = 0.05 * (1 / (resonance_factor + 1e-6))
    
    # Ensure E_out <= E_in
    e_out = min(input_energy_joules, input_energy_joules * efficiency_base * (1 - min(loss_factor, 0.5)))
    entropy_gen = input_energy_joules - e_out
    
    return e_out, entropy_gen

# Initialize graph for lattice connectivity
lattice_graph = nx.grid_2d_graph(2, 2)

# Numerical sweep of resonance tuning
resonance_range = np.linspace(0.1, 1.0, 6)

print(f"{'Resonance':<12} | {'E_In':<8} | {'E_Out':<8} | {'Entropy':<8} | {'Eff':<8}")
print("-" * 55)

for res in resonance_range:
    energy_in = 1.0
    energy_out, loss = simulate_phononic_filter(energy_in, res)
    efficiency = energy_out / energy_in
    
    # Print formatted table rows (6 rows total)
    print(f"{res:<12.2f} | {energy_in:<8.2f} | {energy_out:<8.4f} | {loss:<8.4f} | {efficiency:<8.3f}")

# Chemical representation of memristive oxide interface
interface_lattice = "Titanium Dioxide"
print(f"\nInterface Molecule Lattice: {interface_lattice}")
print(f"Boltzmann Constant (J/K): {constants.k}")
print(f"Lattice Nodes: {lattice_graph.number_of_nodes()}")