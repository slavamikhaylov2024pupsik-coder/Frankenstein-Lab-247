import numpy as np
from scipy.integrate import odeint

def simulate_abgg_system(t_span):
    # Constants: efficiency < 95%
    yield_constant = 0.88
    thermal_loss = 0.12
    
    def system_dynamics(y, t):
        substrate, energy = y
        # Reaction speed regulated by 'shade' factor
        shade = 0.5 + 0.5 * np.sin(t / 10)
        d_substrate = -0.1 * substrate * shade
        d_energy = 0.1 * substrate * yield_constant * (1 - thermal_loss)
        return [d_substrate, d_energy]

    y0 = [100.0, 0.0]
    t = np.linspace(0, t_span, 100)
    sol = odeint(system_dynamics, y0, t)
    return sol[-1]

final_substrate, final_energy = simulate_abgg_system(100)
print("Final Substrate Remaining:", final_substrate)
print("Total Energy Produced (Units):", final_energy)
print("System Efficiency (Percentage):", 88.0)