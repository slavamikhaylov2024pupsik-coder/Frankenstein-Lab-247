import numpy as np
from scipy.stats import norm

def simulate_bmfl_cycle(cycles=6):
    """
    Simulation of FeRh/Bio-interface equilibrium.
    E_in: Energy input from entropy/degradation.
    Efficiency: 85-92% (constrained < 95%).
    """
    efficiency = 0.91
    
    # Initialize storage using numpy arrays
    cycles_arr = np.arange(1, cycles + 1)
    e_in_arr = 100.0 + (cycles_arr * 5.5)
    e_out_arr = e_in_arr * efficiency
    e_loss_arr = e_in_arr - e_out_arr
    
    # State: 1 = Rigid/AFM, 0 = Fluid/FM
    # Using scipy to simulate state transition probability
    states = (norm.cdf(e_in_arr, loc=120, scale=20) > 0.5).astype(int)
    
    print(f"{'Cycle':<8} | {'E_In':<8} | {'E_Out':<8} | {'Loss':<8} | {'State'}")
    print("-" * 50)
    
    for i in range(cycles):
        print(f"{cycles_arr[i]:<8} | {e_in_arr[i]:<8.2f} | {e_out_arr[i]:<8.2f} | {e_loss_arr[i]:<8.2f} | {states[i]}")

if __name__ == "__main__":
    simulate_bmfl_cycle(6)