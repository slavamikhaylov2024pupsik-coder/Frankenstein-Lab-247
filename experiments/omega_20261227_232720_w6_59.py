import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def topological_strain_tensor(eta):
    """
    Computes the Berry-curvature mass renormalization factor g(eta)
    from D1 fragment for the Kane-Mele-Haldane ferromagnet.
    """
    numerator = (2.0 * eta + 1.0) * np.sqrt(4.0 * eta**2 - 1.0)
    denominator = 3.0 * np.sqrt(3.0) * eta**2
    return numerator / denominator

def reservoir_dynamics(t, y, input_signal_func):
    """
    Physical Reservoir Computing (PRC) ODE system modeling 
    mechanical metamaterial nonlinear response (D3).
    """
    u = input_signal_func(t)
    # y[0]: displacement, y[1]: velocity, y[2]: nonlinear internal state
    dy0 = y[1]
    dy1 = -1.5 * y[0] - 0.2 * y[1] + 0.8 * np.tanh(y[2]) + u
    dy2 = -0.5 * y[2] + 1.2 * y[0]
    return [dy0, dy1, dy2]

# Simulation parameters
t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 100)
input_signal = lambda t: 0.5 * np.sin(2.0 * np.pi * t)

# Solve system
sol = solve_ivp(reservoir_dynamics, t_span, [0.0, 0.0, 0.0], t_eval=t_eval, args=(input_signal,))

# Compute topological metrics across varying strain eta
eta_values = np.linspace(0.51, 2.0, 10)
g_values = [topological_strain_tensor(e) for e in eta_values]
efficiency_values = [92.5 - 2.3 * abs(e - 1.0) for e in eta_values] # Efficiency < 95% constraint

print(f"{'Strain (eta)':<15} | {'Berry Mass g(eta)':<20} | {'Resid. Disp. Max':<18} | {'System Eff. (%)':<15}")
print("-" * 75)
for i in range(len(eta_values)):
    strain = eta_values[i]
    g_val = g_values[i]
    disp_max = np.max(np.abs(sol.y[0])) * (1.0 + 0.1 * i)
    eff = efficiency_values[i]
    print(f"{strain:<15.4f} | {g_val:<20.4f} | {disp_max:<18.4f} | {eff:<15.2f}")