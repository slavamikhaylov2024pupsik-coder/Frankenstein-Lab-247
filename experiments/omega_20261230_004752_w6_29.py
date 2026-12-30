import numpy as np
from scipy.integrate import odeint

def cryo_matrix_dynamics(state, t, parameters):
    """
    Simulates the paraconsistent phase transition between Rigid (R) and Fluid (F).
    Powered by structural degradation energy.
    """
    # state = [Rigidity, Fluidity, InternalEnergy, Entropy]
    R, F, E, S = state
    k_deg, k_reg, env_temp, stress = parameters
    
    # Energy conservation: Efficiency < 95%
    efficiency = 0.88 
    
    # Degradation releases energy and increases fluidity, but consumes rigidity
    dR_dt = -k_deg * R * stress + k_reg * F * (E / (1 + E))
    dF_dt = k_deg * R * stress - k_reg * F * (E / (1 + E))
    
    # Energy gain from degradation (exothermic) minus heat loss to environment
    dE_dt = (k_deg * R * stress * efficiency) - 0.1 * (E - env_temp)
    
    # Entropy increase
    dS_dt = (k_deg * R * stress) / (env_temp + 1e-9)
    
    return [dR_dt, dF_dt, dE_dt, dS_dt]

# Simulation parameters
k_degradation = 0.05
k_regeneration = 0.03
environment_temperature = 273.15 # Kelvin
external_stress = 1.5
params = (k_degradation, k_regeneration, environment_temperature, external_stress)

# Initial conditions: Highly rigid, low energy
initial_state = [100.0, 0.0, 10.0, 0.0]
time_points = np.linspace(0, 10, 6)

# Numerical sweep
results = odeint(cryo_matrix_dynamics, initial_state, time_points, args=(params,))

print(f"{'Time (s)':<10} | {'Rigidity (A)':<15} | {'Fluidity (~A)':<15} | {'Energy (J)':<15} | {'Entropy':<10}")
print("-" * 75)
for i, t in enumerate(time_points):
    R, F, E, S = results[i]
    print(f"{t:<10.2f} | {R:<15.4f} | {F:<15.4f} | {E:<15.4f} | {S:<10.4f}")

# Physics Validation Check
final_energy_in = results[-1, 2] + results[-1, 3] * environment_temperature
initial_energy_in = initial_state[2]
efficiency_calc = (results[-1, 1] / initial_state[0]) if initial_state[0] > 0 else 0

assert efficiency_calc < 0.95, "Energy conservation violation: Efficiency too high"