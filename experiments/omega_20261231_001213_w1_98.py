import numpy as np
import scipy.integrate as integrate

def simulate_bsiph_cycle(t_max=100.0, num_steps=100):
    time_points = np.linspace(0.0, t_max, num_steps)
    
    # Parameters for degradation-power-healing cycle
    k_deg = 0.03      # Polymer degradation rate
    k_metab = 0.02    # Archaea metabolic efficiency
    k_heal = 0.015    # Structural self-healing rate
    
    # State variables: [Polymer Mass (M), Metabolic Power (P_met), Structural Rigidity (R)]
    def derivatives(y, t):
        M, P_m, R = y
        dM_dt = -k_deg * M + k_heal * R * 0.1
        dP_m_dt = k_metab * (k_deg * M) - 0.01 * P_m
        dR_dt = k_metab * P_m - k_heal * R
        return [dM_dt, dP_m_dt, dR_dt]
    
    initial_state = [10.0, 0.5, 5.0]
    solution = integrate.odeint(derivatives, initial_state, time_points)
    
    results = []
    print("--- BSIPH Numerical Simulation Sweep (t, Polymer_Mass, Metabolic_Power, Rigidity, Eff) ---")
    print(f"{'Time':<8} | {'Mass':<8} | {'Power':<8} | {'Rigidity':<8} | {'Eff(%)':<8}")
    print("-" * 50)
    
    for i in range(num_steps):
        t = time_points[i]
        M, P_m, R = solution[i]
        # Energy output bounded by degradation input, efficiency strictly < 95%
        input_energy = max(k_deg * M * 10.0, 0.001)
        output_energy = min(P_m * 5.0, input_energy * 0.88)
        efficiency = (output_energy / input_energy) * 100.0
        
        results.append((t, M, P_m, R, efficiency))
        if i % (num_steps // 10) == 0:
            print(f"{t:<8.2f} | {M:<8.3f} | {P_m:<8.3f} | {R:<8.3f} | {efficiency:<8.2f}")
            
    return results

if __name__ == "__main__":
    simulate_bsiph_cycle()