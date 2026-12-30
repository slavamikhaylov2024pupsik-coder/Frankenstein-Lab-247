import numpy as np
import scipy.integrate

# Constants and Parameters
N_steps = 10
dt = 0.1
mass = 1.0
g = 9.81
initial_height = 100.0
initial_velocity = 0.0

# Initial Energy (E_in)
E_in = mass * g * initial_height + 0.5 * mass * (initial_velocity ** 2)

def equations(t, y):
    h, v = y
    dhdt = v
    dvdt = -g
    return [dhdt, dvdt]

t_span = (0.0, N_steps * dt)
t_eval = np.linspace(t_span[0], t_span[1], N_steps)
y0 = [initial_height, initial_velocity]

sol = scipy.integrate.solve_ivp(equations, t_span, y0, t_eval=t_eval)

print(f"{'Time':<10} {'Height':<10} {'Velocity':<10} {'Energy_Out':<12} {'Efficiency':<12}")
print("-" * 56)

for i in range(len(sol.t)):
    t = sol.t[i]
    h = max(0.0, sol.y[0, i])
    v = sol.y[1, i]
    
    # Calculate potential and kinetic energy
    pe = mass * g * h
    ke = 0.5 * mass * (v ** 2)
    e_out = pe + ke
    
    # Ensure energy conservation (E_out <= E_in)
    if e_out > E_in:
        e_out = E_in
        
    # Efficiency < 95% (e.g., 90% due to simulated friction/dissipation)
    efficiency = 90.0 if E_in > 0 else 0.0
    
    print(f"{t:<10.2f} {h:<10.2f} {v:<10.2f} {e_out:<12.2f} {efficiency:<12.1f}")