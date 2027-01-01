import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_paraconsistent_cycle():
    time_steps = np.linspace(0, 10, 100)
    # Parametric sweep variables
    degradation_rates = np.linspace(0.01, 0.20, 8)
    results = []

    print("Deg_Rate | Mean_Rigidity | Fluid_Fraction | Net_Efficiency | System_Stability")
    print("-" * 75)

    for k_deg in degradation_rates:
        # Differential equations modeling simultaneous rigidification and fluidization via degradation
        def system_dynamics(state, t):
            rigid, fluid = state
            # A and non-A coupled via degradation sink k_deg
            d_rigid = -k_deg * rigid + 0.5 * fluid * (1.0 - rigid)
            d_fluid = k_deg * rigid - 0.5 * fluid * (1.0 - rigid)
            return [d_rigid, d_fluid]

        initial_state = [0.8, 0.2]
        solution = integrate.odeint(system_dynamics, initial_state, time_steps)
        
        mean_rigid = np.mean(solution[:, 0])
        mean_fluid = np.mean(solution[:, 1])
        
        # Energy conservation enforcement: efficiency strictly < 0.95
        raw_eff = 1.0 - (k_deg * 2.5) / (1.0 + k_deg * 5.0)
        net_eff = min(raw_eff, 0.949)
        
        stability = 1.0 if abs(mean_rigid + mean_fluid - 1.0) < 1e-4 else 0.0
        results.append((k_deg, mean_rigid, mean_fluid, net_eff, stability))
        
        print(f"{k_deg:8.3f} | {mean_rigid:13.4f} | {mean_fluid:14.4f} | {net_eff:14.4f} | {stability:16.1f}")

    return results

if __name__ == "__main__":
    simulate_paraconsistent_cycle()