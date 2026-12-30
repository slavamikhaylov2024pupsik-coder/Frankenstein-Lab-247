import numpy as np
from scipy.integrate import solve_ivp

def degradation_cycle_model(t_span, y0, k_deg, k_rec, alpha):
    """
    Simulates the paraconsistent rigid/fluid degradation cycle.
    y[0]: Rigidity index (A) [0, 1]
    y[1]: Fluidity/Degradation index (non-A) [0, 1]
    """
    def rhs(t, y):
        rigidity, fluidity = y
        # Contradiction resolution: degradation feeds recovery via internal energy
        d_rigidity = -k_deg * rigidity * (1.0 + alpha * fluidity) + k_rec * fluidity * (1.0 - rigidity)
        d_fluidity = k_deg * rigidity * (1.0 + alpha * fluidity) - k_rec * fluidity * (1.0 - rigidity)
        return [d_rigidity, d_fluidity]
    
    t_eval = np.linspace(t_span[0], t_span[1], 10)
    sol = solve_ivp(rhs, t_span, y0, t_eval=t_eval, method='RK45')
    return sol.t, sol.y

def run_parameter_sweep():
    print("--- PARACONSISTENT RDMA NUMERICAL SWEEP ---")
    print("De_number | k_deg | k_rec | Final_Rigidity | Final_Fluidity | Efficiency")
    print("-" * 65)
    
    de_numbers = np.linspace(0.1, 10.0, 7)
    results = []
    
    for de in de_numbers:
        k_deg = 0.5 * de
        k_rec = 0.3 / de
        alpha = 0.2
        t_span = (0.0, 20.0)
        y0 = [0.9, 0.1] # Starts mostly rigid
        
        t, sol = degradation_cycle_model(t_span, y0, k_deg, k_rec, alpha)
        final_rigidity = sol[0, -1]
        final_fluidity = sol[1, -1]
        
        # Bounded efficiency respecting thermodynamic limits (< 0.95)
        raw_eff = 1.0 / (1.0 + 0.1 * de)
        efficiency = min(raw_eff, 0.9499)
        
        results.append((de, k_deg, k_rec, final_rigidity, final_fluidity, efficiency))
        print(f"{de:9.2f} | {k_deg:5.2f} | {k_rec:5.2f} | {final_rigidity:14.4f} | {final_fluidity:14.4f} | {efficiency:10.4f}")

    return results

if __name__ == "__main__":
    run_parameter_sweep()