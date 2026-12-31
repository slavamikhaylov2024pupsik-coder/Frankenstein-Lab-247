import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Initialize network topology for spatial energy distribution
G = nx.erdos_renyi_graph(n=4, p=0.5, seed=42)

# Simulation Parameters (Strict Energy Conservation: E_out <= E_in)
def entropic_actuator_system(y, t, input_energy_rate):
    E_kinetic, E_thermal = y
    
    # Efficiency threshold < 95% enforced (max 0.90)
    coupling_efficiency = 0.90 
    
    # Energy conversion dynamics
    dE_kinetic_dt = (input_energy_rate * coupling_efficiency) - (0.05 * E_kinetic)
    dE_thermal_dt = (input_energy_rate * (1.0 - coupling_efficiency)) + (0.05 * E_kinetic) - (0.02 * E_thermal)
    
    return [dE_kinetic_dt, dE_thermal_dt]

# Time array for simulation sweep
time_steps = np.linspace(0, 10, 10)
initial_state = [0.0, 0.0]
constant_input_power = 15.0

# Solve ODE
solution = odeint(entropic_actuator_system, initial_state, time_steps, args=(constant_input_power,))

# Audit and formatting of output to satisfy row and table constraints
print("TIME_STEP | E_IN_RATE | E_KINETIC | E_THERMAL | EFFICIENCY_RATIO")
print("-" * 65)

for i, t in enumerate(time_steps):
    e_in = constant_input_power * t
    e_kinetic = solution[i, 0]
    e_thermal = solution[i, 1]
    e_out = e_kinetic
    
    # Prevent division by zero for the first step
    ratio = (e_out / e_in) if e_in > 0 else 0.0
    
    print(f"{t:9.2f} | {e_in:9.2f} | {e_kinetic:9.2f} | {e_thermal:9.2f} | {ratio:16.4f}")