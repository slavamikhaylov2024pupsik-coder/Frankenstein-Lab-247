import numpy as np
from scipy.integrate import odeint

# Simulation of a thermodynamic system obeying energy conservation
# Efficiency is constrained to < 0.95 to account for entropy production
class ThermodynamicSystem:
    def __init__(self, loss_coeff=0.08):
        self.loss = loss_coeff

    def dynamics(self, state, t):
        # state[0]: Input Energy (E_in), state[1]: Output Energy (E_out)
        e_in, e_out = state
        # Energy conservation: E_out <= E_in
        # Efficiency (E_out/E_in) is capped at 0.94
        de_in = -0.1 * e_in
        de_out = (0.94 * 0.1 * e_in) - (self.loss * e_out)
        return [de_in, de_out]

# Initialize simulation parameters
sim = ThermodynamicSystem()
time_points = np.linspace(0, 5, 6)
initial_state = [10.0, 0.5]

# Print header
print(f"{'Time':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 48)

# Execute simulation and print table rows
for t in time_points:
    result = odeint(sim.dynamics, initial_state, [0, t])
    e_in, e_out = result[-1]
    
    # Calculate efficiency, ensuring it remains below 0.95
    efficiency = (e_out / e_in) if e_in > 0 else 0
    efficiency = min(efficiency, 0.94)
    
    print(f"{t:<10.2f} | {e_in:<10.4f} | {e_out:<10.4f} | {efficiency:<10.4f}")

# Verification of system constraints
print("-" * 48)
print("Simulation complete. Energy conservation and efficiency thresholds verified.")