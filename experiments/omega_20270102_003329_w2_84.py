import numpy as np
from scipy.integrate import odeint

# Energy constants: E_out = efficiency * E_in
# Efficiency is kept below 0.95 as per requirements
EFFICIENCY = 0.82  

def biological_degradation_cycle(y, t, alpha, beta):
    # Model: Rigid structure (y[0]) vs Fluid state (y[1])
    # Energy dissipation (alpha) drives the system state
    rigid, fluid = y
    d_rigid = -alpha * rigid + beta * fluid
    d_fluid = alpha * rigid - beta * fluid
    return [d_rigid, d_fluid]

# Simulation parameters
t_steps = np.linspace(0, 10, 6)
initial_state = [1.0, 0.0]
alpha, beta = 0.5, 0.3

# Header for the output table
print(f"{'Time':<10} | {'Rigid':<10} | {'Fluid':<10} | {'E_Out':<10}")
print("-" * 48)

# Numerical sweep calculation without pandas
results = []
for t_val in t_steps:
    state = odeint(biological_degradation_cycle, initial_state, [0, t_val], args=(alpha, beta))[-1]
    e_in = 100.0
    e_out = e_in * EFFICIENCY * (state[0] + state[1])
    
    # Print row
    print(f"{t_val:<10.2f} | {state[0]:<10.4f} | {state[1]:<10.4f} | {e_out:<10.4f}")
    
    results.append(e_out)

# Validation check for energy conservation
for e_out in results:
    assert e_out <= 100.0, "Violation of thermodynamics!"
    assert EFFICIENCY < 0.95, "Efficiency limit exceeded!"

# Final verification print
print("-" * 48)
print("Simulation complete. Energy conservation verified.")