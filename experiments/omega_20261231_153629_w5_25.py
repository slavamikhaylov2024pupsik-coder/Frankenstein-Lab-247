import numpy as np
import scipy.constants as const
import networkx as nx

# Constants: Energy conservation and thermodynamic efficiency
EFFICIENCY_LIMIT = 0.95

def simulate_synaptic_cycle(degradation_rate, flux_input):
    """
    Simulates the energy balance of the FeRh-LiquidMetal synapse.
    E_out = E_in * efficiency * (1 - degradation)
    """
    e_in = flux_input * 1.602e-19  # Joules
    # Efficiency is penalized by entropy production (degradation)
    # Ensure efficiency remains below 95%
    efficiency = min(0.85 * (1 - degradation_rate), EFFICIENCY_LIMIT)
    e_out = e_in * efficiency
    
    return e_in, e_out

def run_sweep():
    rates = np.linspace(0.01, 0.5, 6)
    inputs = [1.0, 2.5, 5.0, 7.5]
    
    # Header
    header = f"{'Degradation':<12} | {'Eff_1':<8} | {'Eff_2':<8} | {'Eff_3':<8} | {'Eff_4':<8}"
    print(header)
    print("-" * len(header))
    
    for r in rates:
        row_data = [f"{r:.2f}"]
        for i in inputs:
            e_in, e_out = simulate_synaptic_cycle(r, i)
            # Calculate efficiency ratio
            eff_ratio = e_out / e_in
            row_data.append(f"{eff_ratio:.4f}")
        
        print(f"{row_data[0]:<12} | {row_data[1]:<8} | {row_data[2]:<8} | {row_data[3]:<8} | {row_data[4]:<8}")

if __name__ == "__main__":
    # Using networkx to represent the synaptic graph structure
    G = nx.Graph()
    G.add_edge("FeRh", "LiquidMetal", weight=0.85)
    
    print("Numerical sweep of degradation-to-efficiency ratio:")
    print("System state: Operational")
    run_sweep()