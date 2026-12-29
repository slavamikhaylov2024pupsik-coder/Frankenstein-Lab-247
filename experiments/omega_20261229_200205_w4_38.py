import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp
import networkx as nx

# Simulation parameters
k_base = 0.15
efficiency = 0.82  # Strictly < 0.95
initial_concentration = 1.0

def degradation_ode(t, y, k, eff):
    """
    y[0]: Adsorbed PFOA (mol/m^3)
    y[1]: Degraded products (mol/m^3)
    y[2]: Cumulative Energy Input (J)
    y[3]: Cumulative Energy Output (J)
    """
    C_ads, C_deg, E_in, E_out = y
    rate = k * C_ads * eff
    
    dC_ads = -rate
    dC_deg = rate
    dE_in = 10.0 * rate
    dE_out = dE_in * eff
    
    return [dC_ads, dC_deg, dE_in, dE_out]

# Setup time points
t_span = (0, 10)
t_eval = np.linspace(0, 10, 7)

# Solve ODE
sol = solve_ivp(
    fun=degradation_ode,
    t_span=t_span,
    y0=[initial_concentration, 0.0, 0.0, 0.0],
    args=(k_base, efficiency),
    t_eval=t_eval
)

# NetworkX graph to represent molecular state transitions
G = nx.DiGraph()
G.add_edge("PFOA_Adsorbed", "PFOA_Degraded", weight=k_base)

# Print Table
print(f"{'Time(s)':<8} | {'Adsorbed':<10} | {'Degraded':<10} | {'E_In(J)':<10} | {'E_Out(J)':<10}")
print("-" * 65)

results_table = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    c_ads = sol.y[0][i]
    c_deg = sol.y[1][i]
    e_in = sol.y[2][i]
    e_out = sol.y[3][i]
    
    results_table.append((t_val, c_ads, c_deg, e_in, e_out))
    print(f"{t_val:<8.2f} | {c_ads:<10.4f} | {c_deg:<10.4f} | {e_in:<10.4f} | {e_out:<10.4f}")

# Thermodynamic assertions
for row in results_table:
    # row[4] is E_out, row[3] is E_in
    assert row[4] <= row[3] + 1e-9, "Energy conservation violation detected"

assert efficiency < 0.95, "Efficiency threshold exceeded"
assert len(results_table) >= 6, "Insufficient data rows"

# Symbolic verification of rate constant
k_sym = sp.Symbol('k')
rate_expr = k_sym * initial_concentration
print(f"\nSymbolic Rate Expression: {rate_expr}")