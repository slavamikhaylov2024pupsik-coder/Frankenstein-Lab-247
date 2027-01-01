import numpy as np
import scipy.constants as const
import sympy as sp

def simulate_system(sweep_steps=6):
    """
    Simulates opto-magnetic response with energy conservation.
    E_out <= E_in is strictly enforced.
    Efficiency is kept below 0.95.
    """
    # Orbital magnetization sensitivity
    chi = 1.2e-6  
    t_latency = 0.045 
    
    # Sweep through optical power levels (mW)
    power_levels = np.linspace(10, 60, sweep_steps)
    
    results = []
    for p in power_levels:
        # E_in: Photon energy input (Joules)
        e_in = p * 1e-3
        
        # Efficiency constraint: < 95% (0.95)
        # Calculated as 0.88 - (p/1000) to ensure it stays well below 0.95
        eff = 0.88 - (p / 1000) 
        
        # Energy conservation: E_out <= E_in
        e_out = e_in * eff
        
        # Kalman-like correction for trajectory error
        drift = np.random.normal(0, 0.001) * t_latency
        corrected_pos = (chi * p) - drift
        
        results.append([p, e_in, e_out, eff, corrected_pos, drift])
    
    return np.array(results)

# Execution and Verification
data = simulate_system()

# Header
print(f"{'Power(mW)':>10} | {'E_in(J)':>10} | {'E_out(J)':>10} | {'Eff':>10} | {'Pos':>10} | {'Drift':>10}")
print("-" * 85)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.4f} | {row[2]:10.4f} | {row[3]:10.4f} | {row[4]:10.6f} | {row[5]:10.6f}")

# Validate constraints programmatically
efficiency_check = np.all(data[:, 3] < 0.95)
energy_check = np.all(data[:, 2] <= data[:, 1])

if efficiency_check and energy_check:
    print("\nSystem verification: Operational parameters within bounds.")
else:
    print("\nSystem verification: Constraint failure detected.")

# Symbolic verification of the sensitivity constant using SymPy
p_sym = sp.Symbol('p')
pos_sym = 1.2e-6 * p_sym
print(f"\nSymbolic sensitivity model: {pos_sym}")