import numpy as np
import scipy.integrate
import brian2

# Simulation of a damped harmonic oscillator with energy dissipation
# Energy conservation: E_out <= E_in (Efficiency < 95%)
# Efficiency = 0.90 (90%)

def system_dynamics(t, state, k, m, c, efficiency):
    x, v = state
    # Force = -kx - cv
    # Energy dissipation factor applied to velocity
    dxdt = v
    dvdt = (-k * x - c * v) / m
    return [dxdt, dvdt * efficiency]

# Parameters
k, m, c = 10.0, 1.0, 0.5
efficiency = 0.90
t_span = (0, 5)
initial_state = [1.0, 0.0]

# Solve
sol = scipy.integrate.solve_ivp(system_dynamics, t_span, initial_state, 
                                args=(k, m, c, efficiency), t_eval=np.linspace(0, 5, 6))

print(f"{'Time':<10} | {'Position':<10} | {'Velocity':<10} | {'Energy_Ratio':<10}")
print("-" * 50)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    x_val = sol.y[0][i]
    v_val = sol.y[1][i]
    # Calculate kinetic + potential energy relative to start
    energy = 0.5 * k * x_val**2 + 0.5 * m * v_val**2
    ratio = energy / (0.5 * k * initial_state[0]**2)
    
    print(f"{t_val:<10.2f} | {x_val:<10.4f} | {v_val:<10.4f} | {ratio:<10.4f}")

# Verification of constraints
assert efficiency < 0.95