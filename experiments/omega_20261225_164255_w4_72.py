import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, intensity, humidity):
    # state[0]: charge_density (C/m^2)
    # state[1]: surface_area_ratio (0.1 to 1.0)
    q, s = state
    
    # Physics constants
    eff = 0.88
    leakage = 0.05
    
    # D1 Physics: MOSCAP charging model
    dqdt = (intensity * s * eff) - (leakage * q)
    
    # D2/D3 Biology: Surface morphology response to environment
    target_s = np.clip(1.0 - (humidity * 0.5), 0.1, 1.0)
    dsdt = (target_s - s) * 0.1
    
    return [dqdt, dsdt]

t = np.linspace(0, 100, 100)
# Simulation: High light (1.0), low humidity (0.1)
results = odeint(system_dynamics, [0, 0.5], t, args=(1.0, 0.1))

print("Simulation Results (100 steps):")
print(f"Final Charge Density: {results[-1, 0]:.4f} C/m^2")
print(f"Final Surface Area Ratio: {results[-1, 1]:.4f}")
print(f"Operational Efficiency: {0.88 * 100:.2f} %")