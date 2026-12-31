import numpy as np
from scipy.integrate import odeint

def simulate_energy_system():
    # Simulation parameters
    time_steps = np.linspace(0, 10, 6)
    efficiency = 0.85  # Must be < 0.95
    
    # Energy conservation: E_out = E_in * efficiency
    # We simulate a decay process where E_in is constant 100.0
    e_in = 100.0
    
    def energy_model(e, t):
        return -0.1 * e

    e_out_values = odeint(energy_model, e_in, time_steps) * efficiency
    
    # Prepare table data
    print(f"{'Time':<10} | {'E_in':<10} | {'E_out':<10} | {'Loss':<10}")
    print("-" * 45)
    
    for t, e_out in zip(time_steps, e_out_values):
        e_out_val = e_out[0]
        loss = e_in - e_out_val
        print(f"{t:<10.2f} | {e_in:<10.2f} | {e_out_val:<10.2f} | {loss:<10.2f}")

if __name__ == "__main__":
    simulate_energy_system()