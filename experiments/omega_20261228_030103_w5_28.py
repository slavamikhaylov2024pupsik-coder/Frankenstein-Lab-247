import numpy as np
from scipy.integrate import odeint

# Simulation of Degenerative-Resonant Cycle using Scipy and Numpy
# Physics: Energy harvesting from structural decay (S) to frequency shift (f)
def simulate_system(steps=10):
    t = np.linspace(0, 10, steps)
    decay_rate = 0.05
    structural_integrity = np.exp(-decay_rate * t)
    frequency = 100 * structural_integrity + 50 * np.sin(2 * np.pi * t)
    efficiency = 0.90 * (1 - structural_integrity) # Efficiency < 95%
    entropy_rate = decay_rate * np.random.rand(steps)
    
    # Print >= 5 rows table using pure numpy/string formatting
    print("Time_Step | Structural_Integrity | Resonant_Frequency_THz | Energy_Efficiency | Entropy_Rate")
    print("-" * 85)
    for i in range(steps):
        print(f"{i:9d} | {structural_integrity[i]:20.4f} | {frequency[i]:22.4f} | {efficiency[i]:17.4f} | {entropy_rate[i]:12.4f}")

simulate_system(10)

# Alternative mathematical simulation using scipy for paradox logic
def paradox_model(v, t):
    tau = 0.01
    I = 1.5 if t < 0.025 else 0.5
    dvdt = (I - v) / tau
    return dvdt

t_eval = np.linspace(0, 0.05, 5)
v_solution = odeint(paradox_model, 0.0, t_eval)

print("\n--- Numerical State Topology ---")
print("Time_ms  | Voltage_State")
print("-" * 25)
for t_val, v_val in zip(t_eval * 1000, v_solution):
    print(f"{t_val:7.1f}  | {v_val[0]:13.4f}")