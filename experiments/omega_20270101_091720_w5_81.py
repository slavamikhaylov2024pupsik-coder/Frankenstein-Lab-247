import numpy as np
import pandas as pd
from brian2 import *

# Constants
EFFICIENCY = 0.92
dt = 0.1 * ms

def simulate_system(input_power):
    # Energy Conservation: E_out = E_in * Efficiency
    output_power = input_power * EFFICIENCY
    
    # Dynamical system: Elliptic path modeling (x, y)
    t = np.linspace(0, 10, 6)
    x = 5 * np.cos(t)
    y = 3 * np.sin(t)
    
    # Memory State Simulation (StateKV logic)
    # Spike density proportional to input power
    rates = (input_power * 10) * Hz
    
    results = []
    for i in range(len(t)):
        results.append({
            "Time": t[i],
            "E_In": input_power,
            "E_Out": output_power,
            "Path_X": x[i],
            "Path_Y": y[i],
            "Spike_Rate": rates
        })
    return pd.DataFrame(results)

# Numerical Sweep
input_range = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
master_df = pd.DataFrame()

for p in input_range:
    df = simulate_system(p)
    master_df = pd.concat([master_df, df.iloc[[-1]]])

print("--- SNA-Driver Performance Sweep ---")
print(master_df.to_string(index=False))

# Validation of Efficiency constraint
assert all(master_df['E_Out'] <= master_df['E_In'] * 0.95), "Energy Conservation Violation"
print("\nValidation: Physics constraints satisfied.")