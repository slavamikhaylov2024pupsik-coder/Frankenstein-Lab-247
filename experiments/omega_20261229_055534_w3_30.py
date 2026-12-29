import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_capg_cycle():
    time_steps = 1000
    t = np.linspace(0, 50, time_steps)
    
    # State variables: R (Rigidity/Structural Integrity), F (Fluidity/Degradation Rate)
    # Physical contradiction: dR/dt depends on F, dF/dt depends on R (paraconsistent feedback loop)
    def derivative(state, t):
        R, F = state
        alpha = 0.15  # Degradation coefficient
        beta = 0.12   # Biomineralization repair rate
        gamma = 0.05  # Geothermal thermal flux
        
        # A and non-A coexistence: Rigidity degrades into fluid state, which triggers archaebacterial crystallization back to rigidity
        dR_dt = -alpha * R * F + beta * (1.0 - R) * gamma
        dF_dt = alpha * R * F - beta * F * gamma + 0.01 * np.sin(t)
        return [dR_dt, dF_dt]

    initial_state = [0.95, 0.05] # Starts highly rigid
    solution = integrate.odeint(derivative, initial_state, t)
    
    rigidity = solution[:, 0]
    fluidity = solution[:, 1]
    
    # Calculate energy harvesting efficiency (%) bounded under 95%
    efficiency = 85.0 + 9.9 * np.sin(t / 5.0) * (rigidity / (fluidity + 1e-3))
    efficiency = np.clip(efficiency, 10.0, 94.8) # strictly < 95%
    
    print("Step | Rigidity (A) | Fluidity (not-A) | Eff (%) | State")
    print("-" * 55)
    
    results = []
    indices = np.linspace(0, time_steps - 1, 7, dtype=int)
    for idx in indices:
        st = "Rigid-Dominant" if rigidity[idx] > fluidity[idx] else "Fluid-Dynamic"
        row = f"{idx:4d} | {rigidity[idx]:12.4f} | {fluidity[idx]:16.4f} | {efficiency[idx]:7.2f} | {st}"
        print(row)
        results.append((idx, rigidity[idx], fluidity[idx], efficiency[idx]))
        
    return results

if __name__ == "__main__":
    simulate_capg_cycle()