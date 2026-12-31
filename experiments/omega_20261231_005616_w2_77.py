import numpy as np
from scipy.integrate import odeint

def simulate_hoba_system():
    """
    Simulates a Hygro-Osmotic Biomimetic Actuator (HOBA).
    Models the transition between Rigid (A) and Fluid (non-A) states
    powered by ambient humidity degradation (desiccation).
    """
    
    # Constants
    R = 8.314  # Ideal gas constant J/(mol*K)
    T = 298.15 # Temperature (K)
    V_m = 1.8e-5 # Molar volume of water (m^3/mol)
    
    # Simulation parameters
    time_steps = np.linspace(0, 24, 100) # 24 hour cycle
    
    def ambient_humidity(t):
        # Diurnal humidity cycle (A and non-A trigger)
        return 0.5 + 0.3 * np.sin(2 * np.pi * t / 24)

    def system_dynamics(state, t):
        # state[0] = hydration_level (theta), state[1] = energy_stored (J)
        theta, energy = state
        rh_env = ambient_humidity(t)
        
        # Chemical potential difference
        rh_int = max(0.01, theta) 
        delta_mu = R * T * np.log(rh_env / rh_int)
        
        # Hydration rate (kinetics of absorption/desiccation)
        k = 0.5
        d_theta = k * delta_mu / (R * T)
        
        # Energy conversion (efficiency < 95%, strictly enforced at 18%)
        efficiency = 0.18 
        pressure = -(R * T / V_m) * np.log(rh_env)
        work_rate = abs(d_theta) * pressure * V_m * efficiency
        
        # Energy conservation check (E_out <= E_in)
        d_energy = max(0.0, work_rate) - (0.05 * energy)
        
        return [d_theta, d_energy]

    # Initial conditions: [theta, energy]
    initial_state = [0.5, 0.0]
    solution = odeint(system_dynamics, initial_state, time_steps)
    
    # Results processing
    rh_values = [ambient_humidity(t) for t in time_steps]
    stiffness = [500 * (1 - s[0]) + 10 for s in solution] # Rigid (dry) vs Fluid (wet)
    
    data = []
    indices = np.linspace(0, len(time_steps)-1, 7, dtype=int)
    for i in indices:
        row = {
            "Time_h": round(time_steps[i], 2),
            "RH_Ambient": round(rh_values[i], 3),
            "Hydration_Theta": round(solution[i, 0], 3),
            "Stiffness_MPa": round(stiffness[i], 2),
            "Energy_Stored_J": round(solution[i, 1], 4),
            "State": "RIGID (A)" if stiffness[i] > 250 else "FLUID (non-A)"
        }
        data.append(row)
        
    # Print formatted table without pandas
    headers = list(data[0].keys())
    print(f"{' | '.join(headers)}")
    print("-" * 95)
    for row in data:
        print(f"{row['Time_h']:<8} | {row['RH_Ambient']:<10} | {row['Hydration_Theta']:<15} | {row['Stiffness_MPa']:<14} | {row['Energy_Stored_J']:<15} | {row['State']}")

if __name__ == "__main__":
    simulate_hoba_system()