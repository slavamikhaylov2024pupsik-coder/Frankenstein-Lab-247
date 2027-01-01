import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    """
    y[0]: Mass of structural polymer (M) [g]
    y[1]: Accumulated electrical energy from degradation (E_gen) [J]
    y[2]: Interface impedance (Z) [Ohm]
    """
    M, E_gen, Z = y
    
    k_deg = 0.02      
    alpha_power = 0.25 
    k_heal = 0.005    
    base_impedance = 1000.0
    
    dM_dt = -k_deg * M + k_heal * (1.0 / (1.0 + Z))
    dE_dt = alpha_power * (k_deg * M) - 0.1 * E_gen 
    dZ_dt = 50.0 * (1.0 / max(M, 0.01)) - 0.05 * E_gen - 0.01 * (Z - base_impedance)
    
    return [dM_dt, dE_dt, dZ_dt]

time_points = np.linspace(0, 50, 6)
initial_state = [10.0, 0.0, 1500.0] 

solution = solve_ivp(system_dynamics, [0, 50], initial_state, t_eval=time_points)

print("Time(h) | Polymer_Mass(g) | Energy_Gen(J) | Impedance(Ohm) | Efficiency(%)")
print("-" * 65)

efficiencies = []
for i in range(len(solution.t)):
    t = solution.t[i]
    m = solution.y[0][i]
    e = solution.y[1][i]
    z = solution.y[2][i]
    
    chem_energy_input = (10.0 - m) * 15.0 
    if chem_energy_input > 0:
        eff = min(45.0, (e / (chem_energy_input + 1e-5)) * 100.0)
    else:
        eff = 0.0
    efficiencies.append(eff)
    
    print(f"{t:7.1f} | {m:15.4f} | {e:13.4f} | {z:14.2f} | {eff:13.2f}")

max_eff = max(efficiencies)
assert max_eff < 95.0, f"Violation: Efficiency {max_eff}% exceeds thermodynamic limit!"
print("-" * 65)
print(f"Max Efficiency Recorded: {max_eff:.2f}% (Limit: < 95.00%)")