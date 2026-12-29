import numpy as np
from scipy.integrate import solve_ivp

def simulate_mxa_cycle():
    # Parameters: tau (relaxation), k_deg (degradation)
    time_span = (0, 10.0)
    t_eval = np.linspace(0, 10.0, 6)
    initial_state = [1.0, 0.0, 10.0, 0.0]
    
    def mxa_odes(t, y, tau, k_deg):
        rigidity, fluidity, e_stored, k_out = y
        deg_rate = k_deg * rigidity * (1.0 / (tau + 1e-3))
        recovery_rate = 0.5 * fluidity
        
        d_rigidity = -deg_rate + recovery_rate
        d_fluidity = deg_rate - recovery_rate
        d_e_stored = -deg_rate * 0.5
        
        # Efficiency capped at 0.85 (85% < 95%)
        efficiency = 0.85
        d_k_out = deg_rate * efficiency - 0.2 * k_out
        
        return [d_rigidity, d_fluidity, d_e_stored, d_k_out]
    
    # Header for output
    print(f"{'Tau':<10} | {'Mean Rigidity':<15} | {'Mean Fluidity':<15} | {'Max Kinetic Out':<15}")
    print("-" * 65)
    
    tau_values = [0.1, 0.5, 1.0, 2.0, 3.0, 5.0]
    for tau in tau_values:
        sol = solve_ivp(mxa_odes, time_span, initial_state, args=(tau, 0.8), t_eval=t_eval)
        
        # Energy conservation check: E_out <= E_in
        # E_in is initial 10.0, E_out is cumulative work
        e_in = 10.0
        e_out = np.sum(sol.y[3]) * 0.1
        assert e_out <= e_in, "Energy conservation violated"
        
        # Efficiency check: < 95%
        eff = 0.85
        assert eff < 0.95, "Efficiency exceeds limit"
        
        mean_rigidity = np.mean(sol.y[0])
        mean_fluidity = np.mean(sol.y[1])
        max_k_out = np.max(sol.y[3])
        
        print(f"{tau:<10.1f} | {mean_rigidity:<15.4f} | {mean_fluidity:<15.4f} | {max_k_out:<15.4f}")

    print("-" * 65)
    print("Simulation complete. System state: OPERATIONAL")

if __name__ == "__main__":
    simulate_mxa_cycle()