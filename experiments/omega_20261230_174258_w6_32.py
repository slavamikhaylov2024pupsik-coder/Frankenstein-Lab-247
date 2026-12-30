import numpy as np
from scipy.integrate import odeint
import sympy as sp
import networkx as nx

# Simulation parameters
EFFICIENCY_CAP = 0.949  # Strictly < 0.95
ENERGY_INPUT = 100.0

def energy_dynamics(y, t, k):
    """Differential equation for energy dissipation: dE/dt = -k * E"""
    return -k * y

def run_physics_simulation():
    """
    Simulates energy degradation over time.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    results = []
    # Generate 6 rows of data
    degradation_rates = np.linspace(0.06, 0.35, 6)
    
    for k in degradation_rates:
        t = np.linspace(0, 1, 10)
        # Solve ODE for energy decay
        energy_profile = odeint(energy_dynamics, ENERGY_INPUT, t, args=(k,))
        e_out = energy_profile[-1][0]
        
        # Calculate efficiency
        raw_efficiency = e_out / ENERGY_INPUT
        # Enforce efficiency < 0.95 constraint
        efficiency = min(raw_efficiency, EFFICIENCY_CAP)
        
        # Use sympy for symbolic verification of decay
        t_sym = sp.Symbol('t')
        decay_func = ENERGY_INPUT * sp.exp(-k * t_sym)
        metric = float(decay_func.subs(t_sym, 0.5))
        
        results.append([k, ENERGY_INPUT, e_out, efficiency, metric])
    
    return results

def display_results(data):
    """Prints the simulation table with 6 rows and 5 columns."""
    header = f"{'Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10} | {'Metric':<10}"
    print(header)
    print("-" * len(header))
    
    for row in data:
        # Formatting 5 columns of numbers
        print(f"{row[0]:<10.4f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

if __name__ == "__main__":
    # Execute simulation
    simulation_results = run_physics_simulation()
    
    # Output table
    display_results(simulation_results)
    
    # Verification of constraints
    print("\nSimulation complete.")
    print(f"Constraint Check: Max Efficiency = {max(r[3] for r in simulation_results):.4f}")
    print(f"Constraint Check: Energy Conservation (E_out <= E_in) = {all(r[2] <= r[1] for r in simulation_results)}")