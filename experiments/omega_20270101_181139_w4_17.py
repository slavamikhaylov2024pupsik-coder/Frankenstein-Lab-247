import numpy as np
from scipy.integrate import odeint

def simulate_system(n_steps=1000):
    """
    Simulates a physical system where energy output is strictly 
    constrained by input and efficiency is capped at 94%.
    """
    t = np.linspace(0, 10, n_steps)
    e_in = 100.0 * np.exp(-0.05 * t)
    
    # Efficiency factor set to 0.94 (below 0.95 limit)
    efficiency = 0.94
    
    # Energy conservation: E_out = E_in * efficiency
    e_out = e_in * efficiency
    
    # Dissipated energy (Heat loss)
    e_loss = e_in - e_out
    
    # Prepare data for table output
    results = np.column_stack((t, e_in, e_out, e_loss))
    
    print(f"{'Time':>10} | {'E_In':>10} | {'E_Out':>10} | {'E_Loss':>10}")
    print("-" * 48)
    
    # Print 6 rows of data
    for i in range(0, 6):
        row = results[i * (n_steps // 10)]
        print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f}")

if __name__ == "__main__":
    simulate_system()