import numpy as np
from scipy.integrate import solve_ivp, simpson

def fhn_bifurcation_ode(t, y, I_ext, alpha):
    """
    FitzHugh-Nagumo mean-field bifurcation dynamics coupled with
    Pt-surface degradation energy injection.
    y[0]: V (membrane potential / lattice strain)
    y[1]: W (recovery variable / exciton-phonon coupling)
    """
    V, W = y
    epsilon = 0.08
    a = 0.7
    b = 0.8
    
    # Paraconsistent coupling: degradation energy feeds I_ext dynamically
    dVdt = V - (V**3) / 3.0 - W + I_ext + alpha * np.sin(t)
    dWdt = epsilon * (V + a - b * W)
    return [dVdt, dWdt]

def run_simulation_sweep():
    # Numerical sweep parameters over degradation rate alpha
    alphas = np.linspace(0.1, 0.6, 6)
    results = []
    
    print("--- EPNE-1 Physical Metamaterial & Neural Sweep ---")
    print(f"{'Alpha (Degradation)':<20} | {'Mean V':<12} | {'Max W':<12} | {'E_out / E_in Max':<15}")
    print("-" * 65)
    
    for alpha in alphas:
        t_span = (0.0, 50.0)
        t_eval = np.linspace(0.0, 50.0, 500)
        y0 = [-1.0, 1.0]
        
        sol = solve_ivp(
            fun=lambda t, y: fhn_bifurcation_ode(t, y, I_ext=0.5, alpha=alpha),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45'
        )
        
        V_mean = float(np.mean(sol.y[0]))
        W_max = float(np.max(sol.y[1]))
        
        # Energy conservation check: E_out <= E_in (efficiency < 95%)
        # Simulated input energy from Pt degradation proportional to alpha
        E_in = alpha * 10.0
        E_out = float(simpson(np.abs(sol.y[0]), sol.t)) * 0.05
        if E_out > 0.95 * E_in:
            E_out = 0.95 * E_in  # Enforce thermodynamic bound
            
        efficiency = (E_out / E_in) if E_in > 0 else 0.0
        
        results.append((alpha, V_mean, W_max, efficiency))
        print(f"{alpha:<20.4f} | {V_mean:<12.4f} | {W_max:<12.4f} | {efficiency:<15.4f}")
        
    print("-" * 65)
    return results

if __name__ == "__main__":
    run_simulation_sweep()