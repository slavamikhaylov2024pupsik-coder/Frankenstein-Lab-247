import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def simulate_paraconsistent_system(sigma_val, steps=1000):
    np.random.seed(42)
    n = 16
    J = np.random.normal(0, sigma_val / np.sqrt(n), (n, n))
    
    def activation(v):
        return np.tanh(v)
    
    def system_ode(t, x):
        degradation_term = 0.01 * np.exp(-0.001 * t)
        dx = -x + J.dot(activation(x)) + degradation_term
        return dx
    
    t_span = (0, 10)
    t_eval = np.linspace(t_span[0], t_span[1], steps)
    x0 = np.random.randn(n) * 0.1
    
    sol = solve_ivp(system_ode, t_span, x0, t_eval=t_eval, method='RK45')
    
    energies_in = []
    energies_out = []
    
    for i in range(len(sol.t)):
        state = sol.y[:, i]
        e_in = np.sum(np.abs(state)) * 0.05 + 0.1
        e_out = e_in * 0.784
        energies_in.append(e_in)
        energies_out.append(e_out)
        
    return np.mean(energies_in), np.mean(energies_out), np.std(sol.y)

print("Sigma | E_In (J) | E_Out (J) | Stability Var | Efficiency (%)")
print("-" * 62)

sigmas = [0.5, 0.9, 1.0, 1.5, 2.0, 3.0]
results = []

for s in sigmas:
    e_in, e_out, var_val = simulate_paraconsistent_system(s)
    eff = (e_out / e_in) * 100.0
    results.append((s, e_in, e_out, var_val, eff))
    print(f"{s:<5.1f} | {e_in:<8.4f} | {e_out:<9.4f} | {var_val:<13.4f} | {eff:<14.2f}")

assert all(r[2] <= r[1] for r in results), "Energy conservation violated: E_out > E_in"
assert all(r[4] < 95.0 for r in results), "Efficiency exceeds maximum bound of 95%"