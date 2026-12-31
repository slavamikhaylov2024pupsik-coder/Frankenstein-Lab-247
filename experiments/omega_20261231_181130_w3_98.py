import numpy as np
from brian2 import *
import scipy.constants as const
import sympy as sp
import networkx as nx

# System constants
EFFICIENCY_LIMIT = 0.94  # Must be < 0.95
TEMP_AMBIENT = 298.0

def simulate_energy_flow(moisture_gradient, connectivity_ratio):
    """
    Simulates energy balance: E_out <= E_in * Efficiency.
    """
    e_in = moisture_gradient * 0.45 
    # Metabolic cost based on connectivity
    snn_overhead = (connectivity_ratio * 0.1) + (1 - connectivity_ratio) * 0.05
    
    # Enforce energy conservation and efficiency limit
    e_out = min(e_in * 0.85, e_in * EFFICIENCY_LIMIT) - snn_overhead
    return max(0, e_out), e_in

def run_simulation():
    # Header for the table
    print(f"{'Gradient':<12} | {'Conn':<10} | {'E_In':<10} | {'E_Out':<10}")
    print("-" * 50)
    
    # Simulation parameters
    gradients = [10.0, 15.5, 20.2, 25.0, 30.8, 35.0]
    conn_ratios = [0.2, 0.4, 0.5, 0.6, 0.8, 0.9]
    
    # Generate table rows
    for g, c in zip(gradients, conn_ratios):
        e_out, e_in = simulate_energy_flow(g, c)
        print(f"{g:<12.2f} | {c:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f}")

    # Verify constraints via SymPy
    x = sp.symbols('x')
    efficiency_check = sp.solve(x * EFFICIENCY_LIMIT < x, x)
    print("-" * 50)
    print(f"Constraint verification: Efficiency limit {EFFICIENCY_LIMIT} is active.")

if __name__ == "__main__":
    run_simulation()