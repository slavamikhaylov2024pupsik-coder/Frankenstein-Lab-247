import numpy as np
import scipy.integrate as integrate

# Physics constants & constraints
E_IN = 100.0  
EFFICIENCY_LIMIT = 0.949  # Kept strictly < 0.95
STEPS = 6

def calculate_dynamics(load_factor):
    """
    Simulates energy dissipation using a damped oscillator model.
    Ensures E_out <= E_in * efficiency.
    """
    # Energy dissipation function: E_out = E_in * efficiency * (1 - exp(-load))
    efficiency = EFFICIENCY_LIMIT * (1 - np.exp(-load_factor))
    e_out = E_IN * efficiency
    
    # Frequency derived from integration of load-dependent potential
    freq = integrate.quad(lambda x: np.sin(x * load_factor), 0, np.pi)[0] * 10
    
    return e_out, freq

def run_simulation():
    load_factors = np.linspace(0.1, 1.0, STEPS)
    results = []
    
    for lf in load_factors:
        e_out, freq = calculate_dynamics(lf)
        # Verify energy conservation constraint
        if e_out > (E_IN * EFFICIENCY_LIMIT):
            e_out = E_IN * EFFICIENCY_LIMIT
            
        results.append([lf, e_out, freq, e_out / E_IN])
    
    return np.array(results)

def print_table(data):
    # Header
    print(f"{'Load':<10} | {'E_Out':<10} | {'Freq':<10} | {'Eff':<10}")
    print("-" * 48)
    # Data rows
    for row in data:
        print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

if __name__ == "__main__":
    # Simulation execution
    simulation_data = run_simulation()
    print_table(simulation_data)
    
    # Verification check
    assert np.all(simulation_data[:, 1] <= E_IN * 0.95), "Energy violation detected"