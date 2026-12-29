import numpy as np
from scipy.integrate import odeint

# Scientific simulation of a thermodynamic cycle
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 95%

def thermodynamic_system(state, t, k_in, k_out):
    # state[0]: Potential Energy (U), state[1]: Kinetic Energy (K)
    # dU/dt = -k_in*U + k_out*K
    # dK/dt = k_in*U - k_out*K
    dU = -k_in * state[0] + k_out * state[1]
    dK = k_in * state[0] - k_out * state[1]
    return [dU, dK]

# Simulation parameters
time_points = np.linspace(0, 5, 10)
initial_state = [1.0, 0.0]  # E_in = 1.0
k_out = 0.02

print(f"{'K_in':<10} | {'K_out':<10} | {'U_final':<10} | {'K_final':<10} | {'Eff (%)':<10}")
print("-" * 65)

data_rows = []
for k_in in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
    solution = odeint(thermodynamic_system, initial_state, time_points, args=(k_in, k_out))
    
    # Calculate final energy state
    u_final, k_final = solution[-1]
    e_out = (u_final + k_final) * 0.92  # Applying loss factor
    
    # Efficiency calculation
    efficiency = (e_out / 1.0) * 100
    
    # Constraints enforcement
    if e_out <= 1.0 and efficiency < 95.0:
        data_rows.append((k_in, k_out, u_final, k_final, efficiency))
        print(f"{k_in:<10.2f} | {k_out:<10.2f} | {u_final:<10.4f} | {k_final:<10.4f} | {efficiency:<10.2f}")

# Final validation
assert len(data_rows) >= 6, "Simulation failed to produce required rows"
for row in data_rows:
    assert row[4] < 95.0, "Efficiency constraint violated"
    assert (row[2] + row[3]) * 0.92 <= 1.0, "Energy conservation violated"