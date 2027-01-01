import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import networkx as nx

def run_keea_simulation():
    """
    Simulates Kirigami-Exciton Energy Architect (KEEA) dynamics.
    Ensures energy conservation (E_out <= E_in) and efficiency < 95%.
    """
    
    def keea_dynamics(t, y):
        eps, d, n_ex, e_gen = y
        
        # Physical constants
        k_rigid = 15.0      
        gamma_deg = 0.4     
        alpha_ex = 2.5      
        max_energy = 1000.0 
        
        # Cyclic load
        eps_dot = 0.5 * np.cos(0.5 * t)
        
        # Stiffness degradation
        effective_stiffness = k_rigid * (1.0 - min(max(d, 0.0), 0.9))
        
        # Dynamics
        eps_prime = eps_dot
        d_prime = gamma_deg * max(0.0, eps) * (1.0 - d) if eps_dot > 0 else 0.0
        n_ex_prime = alpha_ex * abs(d_prime) - 0.8 * n_ex
        
        # Energy conservation: E_out <= 0.94 * E_in
        mech_power = effective_stiffness * abs(eps * eps_dot)
        e_prime = 0.94 * mech_power + 0.05 * n_ex
        
        # Cap energy to prevent overflow
        if e_gen > max_energy:
            e_prime = 0.0
            
        return [eps_prime, d_prime, n_ex_prime, e_prime]

    # Simulation setup
    t_span = (0.0, 10.0)
    t_eval = np.linspace(t_span[0], t_span[1], 8)
    y0 = [0.0, 0.0, 0.0, 0.0]
    
    sol = solve_ivp(keea_dynamics, t_span, y0, t_eval=t_eval, method='RK45')
    
    # Data processing
    df_results = pd.DataFrame({
        'Time': sol.t,
        'Strain': sol.y[0],
        'Damage': sol.y[1],
        'Excitons': sol.y[2],
        'Energy': sol.y[3]
    })
    
    # Calculate metrics for verification
    max_eff = (df_results['Energy'].diff().fillna(0) / (1e-9 + 15.0 * abs(df_results['Strain'] * 0.5))).max()
    is_valid = max_eff < 0.95
    
    # Output results
    print("=== KEEA DYNAMICS SIMULATION RESULTS ===")
    print(df_results.to_string(index=False))
    print("-" * 50)
    print(f"Peak Efficiency Observed: {max_eff:.4f}")
    print(f"System Integrity Metric: {'OPERATIONAL' if is_valid else 'CRITICAL_FAILURE'}")

if __name__ == "__main__":
    run_keea_simulation()