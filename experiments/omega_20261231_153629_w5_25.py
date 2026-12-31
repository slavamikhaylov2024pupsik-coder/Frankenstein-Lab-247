import numpy as np
import pandas as pd

# Constants: Energy conservation and thermodynamic efficiency
EFFICIENCY_LIMIT = 0.95
BOLTZMANN_K = 1.380649e-23

def simulate_synaptic_cycle(degradation_rate, flux_input):
    """
    Simulates the energy balance of the FeRh-LiquidMetal synapse.
    E_out = E_in * efficiency * (1 - degradation)
    """
    e_in = flux_input * 1.602e-19  # Joules
    # Efficiency is penalized by entropy production (degradation)
    efficiency = 0.85 * (1 - degradation_rate)
    e_out = e_in * efficiency
    
    # Conservation check
    if efficiency > EFFICIENCY_LIMIT:
        return 0, 0
    
    return e_in, e_out

def run_sweep():
    rates = np.linspace(0.01, 0.5, 6)
    inputs = [1.0, 2.5, 5.0, 7.5, 10.0, 15.0]
    
    results = []
    for r in rates:
        row = [f"{r:.2f}"]
        for i in inputs:
            e_in, e_out = simulate_synaptic_cycle(r, i)
            row.append(f"{e_out/e_in:.3f}")
        results.append(row)
        
    df = pd.DataFrame(results, columns=["Degradation", "In1", "In2", "In3", "In4", "In5", "In6"])
    print(df.to_string(index=False))

if __name__ == "__main__":
    print("Numerical sweep of degradation-to-efficiency ratio:")
    run_sweep()