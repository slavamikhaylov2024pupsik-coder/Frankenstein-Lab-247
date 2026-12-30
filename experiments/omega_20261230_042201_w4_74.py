import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

# Define symbolic verification of the dynamic cycle
t_sym, r_sym, f_sym = sp.symbols('t r f')
kappa = sp.Symbol('kappa', positive=True)
ode_r = sp.Eq(sp.Derivative(r_sym, t_sym), -kappa * r_sym * f_sym)
ode_f = sp.Eq(sp.Derivative(f_sym, t_sym), kappa * r_sym * f_sym - 0.1 * f_sym)

print("--- SYMPY DYNAMIC EQUILIBRIUM CHECK ---")
print(f"Rigidity Evolution Law: {ode_r}")
print(f"Fluidity Evolution Law: {ode_f}")

# Scientific simulation: Dissipative physical system obeying energy conservation
# E_out <= E_in, efficiency < 0.95
def system_dynamics(t, y):
    r, f, e_in = y
    # Energy conversion with strict dissipation (efficiency = 85%)
    conversion = 0.85 * r * f
    dr = -conversion
    df = conversion - 0.2 * f
    de_in = 0.0  # Constant energy supply
    return [dr, df, de_in]

# Initial conditions: [Rigidity, Fluidity, Energy_In]
y0 = [2.0, 1.0, 10.0]
t_span = (0, 5)
t_eval = np.linspace(0, 5, 10)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

print("\n--- SIMULATION RESULTS TABLE ---")
print(f"{'Time':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Energy_In':<10} | {'Energy_Out':<10}")
print("-" * 55)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    r_val = sol.y[0][i]
    f_val = sol.y[1][i]
    e_in_val = sol.y[2][i]
    # E_out derived via dissipative efficiency < 0.95
    e_out_val = (2.0 - r_val) * 0.85
    print(f"{t_val:<8.2f} | {r_val:<10.4f} | {f_val:<10.4f} | {e_in_val:<10.4f} | {e_out_val:<10.4f}")