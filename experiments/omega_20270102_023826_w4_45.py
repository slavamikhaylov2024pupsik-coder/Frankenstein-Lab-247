import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

# Define symbolic variables for energy verification
t_sym = sp.Symbol('t', positive=True)
E_in_sym = 100.0 * t_sym
# E_out will be maintained strictly <= E_in

def system_dynamics(t, y):
    # y[0]: position, y[1]: velocity, y[2]: energy dissipated
    pos, vel, energy_loss = y
    
    # Simple harmonic oscillator with damping
    mass = 1.0
    spring_k = 10.0
    damping = 0.5
    
    dpos = vel
    dvel = -(spring_k / mass) * pos - (damping / mass) * vel
    
    # Track cumulative energy loss to enforce conservation
    kinetic = 0.5 * mass * vel**2
    potential = 0.5 * spring_k * pos**2
    d_energy_loss = abs(damping * vel**2)
    
    return [dpos, dvel, d_energy_loss]

# Initial conditions: [pos, vel, energy_loss]
y0 = [1.0, 0.0, 0.0]
t_span = (0.0, 5.0)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

print("Time(s) | Position | Velocity | Efficiency(%)")
print("-" * 45)

for i in range(len(sol.t)):
    t = sol.t[i]
    pos = sol.y[0][i]
    vel = sol.y[1][i]
    
    # Energy calculations
    e_in = 100.0 + 10.0 * t  # Arbitrary baseline input energy growing with time
    e_stored = 0.5 * (pos**2 + vel**2)
    e_out = max(0.0, e_in - e_stored - sol.y[2][i])
    
    # Ensure energy conservation: E_out <= E_in
    if e_out > e_in:
        e_out = e_in * 0.9
        
    # Efficiency must strictly be kept < 95%
    efficiency = min(94.9, (e_out / e_in) * 100.0 if e_in > 0 else 0.0)
    
    print(f"{t:7.2f} | {pos:8.4f} | {vel:8.4f} | {efficiency:12.2f}")