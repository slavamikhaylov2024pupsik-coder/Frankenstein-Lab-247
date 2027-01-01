import numpy as np
import networkx as nx
from scipy.integrate import odeint

def validate_energy_conservation(e_in, e_out, efficiency_limit=0.95):
    """Enforce strict energy conservation and max efficiency threshold."""
    if e_out > e_in:
        raise ValueError(f"Energy violation: E_out ({e_out}) > E_in ({e_in})")
    efficiency = e_out / e_in if e_in > 0 else 0.0
    if efficiency >= efficiency_limit:
        raise ValueError(f"Efficiency violation: {efficiency} >= {efficiency_limit}")
    return efficiency

def snn_equilibrium_ode(x, t, J, sigma, n):
    """Stochastic recurrent neural network ODE: dx = -x + J * S(x)."""
    S = np.tanh(x)
    dx = -x + np.dot(J, S)
    return dx

def run_multiverse_simulation():
    n = 16
    sigma_vals = np.linspace(0.2, 1.8, 8)
    results = []
    
    np.random.seed(42)
    base_matrix = np.random.randn(n, n)
    
    for idx, sig in enumerate(sigma_vals):
        J = (sig / np.sqrt(n)) * base_matrix
        x0 = np.random.randn(n) * 0.1
        t = np.linspace(0, 5, 25)
        
        sol = odeint(snn_equilibrium_ode, x0, t, args=(J, sig, n))
        final_state_norm = np.linalg.norm(sol[-1])
        
        # Energy metrics computation
        e_in = 10.0 + sig * 2.0
        e_out = float(e_in * 0.3 * (1.0 / (1.0 + np.exp(-final_state_norm))))
        
        eff = validate_energy_conservation(e_in, e_out, efficiency_limit=0.95)
        results.append((sig, final_state_norm, e_in, e_out, eff))
        
    return results

if __name__ == "__main__":
    simulation_data = run_multiverse_simulation()
    
    print("Sigma | Final_Norm | E_In | E_Out | Efficiency")
    print("-" * 50)
    for row in simulation_data:
        print(f"{row[0]:.2f}  | {row[1]:.4f}     | {row[2]:.2f} | {row[3]:.4f} | {row[4]:.4f}")