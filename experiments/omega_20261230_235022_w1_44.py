import numpy as np
from scipy.integrate import odeint

K_B = 1.38e-23
T_CURIE = 673.0  
ETA = 0.85       

def spiking_dynamics(v, t, i_ext, tau):
    v_rest = -70.0
    return (v_rest - v + i_ext) / tau

def calculate_simulation_data(steps=8):
    energy_in = np.linspace(100, 200, steps)
    decay_factor = np.exp(-1 * (energy_in / T_CURIE))
    energy_out = energy_in * ETA - (decay_factor * 5)
    
    efficiency = energy_out / energy_in
    
    t = np.linspace(0, 50, steps)
    v_sim = odeint(spiking_dynamics, -70.0, t, args=(10.0, 10.0))
    
    return np.column_stack((energy_in, energy_out, efficiency, v_sim.flatten()))

data = calculate_simulation_data(8)

print(f"{'E_In':>8} | {'E_Out':>8} | {'Eff':>8} | {'V_Mem':>8}")
print("-" * 40)
for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.4f} | {row[3]:8.2f}")

assert np.all(data[:, 1] <= data[:, 0]), "Energy conservation violation detected"
assert np.all(data[:, 2] < 0.95), "Efficiency exceeded physical limits"

if np.mean(data[:, 2]) < 0.95:
    print("\nSimulation status: OPERATIONAL")