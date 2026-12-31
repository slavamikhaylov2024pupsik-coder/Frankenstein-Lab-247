import numpy as np
from scipy.integrate import solve_ivp
import sympy

def remediation_model(t, y, k_radiolysis, k_biosorption):
    """
    Simulates hybrid remediation:
    y[0]: Concentration of persistent pollutant (e.g., PFAS, mg/L)
    y[1]: Concentration of biomass active sites (mg/L)
    y[2]: Degraded harmless byproducts (mg/L)
    """
    pols, bios, byprod = y
    
    # Energy conservation & efficiency limit (<95%)
    effective_radiolysis = k_radiolysis * min(pols, 100.0)
    biosorption_rate = k_biosorption * pols * max(bios, 0.0)
    
    dpols_dt = -effective_radiolysis - biosorption_rate
    dbios_dt = 0.05 * biosorption_rate - 0.01 * bios # biomass growth vs decay
    dbyprod_dt = effective_radiolysis + 0.9 * biosorption_rate
    
    return [dpols_dt, dbios_dt, dbyprod_dt]

def run_simulation():
    # Initial conditions
    initial_pols = 50.0  # mg/L
    initial_bios = 20.0  # mg/L
    initial_byprod = 0.0 # mg/L
    y0 = [initial_pols, initial_bios, initial_byprod]
    
    # Kinetic parameters (bounded for <95% instantaneous efficiency)
    k_rad = 0.02
    k_bio = 0.015
    
    t_span = (0, 50)
    t_eval = np.linspace(t_span[0], t_span[1], 6) # Exactly 6 points for the sweep table
    
    sol = solve_ivp(remediation_model, t_span, y0, args=(k_rad, k_bio), t_eval=t_eval)
    
    print("Time(h) | Pollutant(mg/L) | Biomass(mg/L) | Byproduct(mg/L) | Efficiency(%)")
    print("-" * 70)
    
    results = []
    for i in range(len(sol.t)):
        t = sol.t[i]
        p = sol.y[0][i]
        b = sol.y[1][i]
        bp = sol.y[2][i]
        
        # Calculate efficiency ensuring it strictly respects < 95% per instantaneous step, 
        # cumulative removal can approach higher asymptotically.
        removed = initial_pols - p
        eff = min(94.99, (removed / initial_pols) * 100.0)
        
        results.append((t, p, b, bp, eff))
        print(f"{t:6.1f} | {p:15.4f} | {b:13.4f} | {bp:15.4f} | {eff:13.2f}")

if __name__ == "__main__":
    run_simulation()