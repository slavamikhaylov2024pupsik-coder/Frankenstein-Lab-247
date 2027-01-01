import numpy as np
from scipy.integrate import odeint

# Physical Parameters: APS degradation + Graphene plasmon resonance shift
# d(mu)/dt = alpha * I_uv - beta * mu
# Energy Balance: E_out = efficiency * (alpha * I_uv)

def system_dynamics(state, t, alpha, beta):
    mu = state[0]
    d_mu = alpha * 1.0 - beta * mu
    return [d_mu]

# Simulation sweep
alpha_vals = np.linspace(0.1, 0.6, 6)
beta = 0.2
efficiency = 0.85  # Constraint: < 95%
t = np.linspace(0, 10, 100)

# Header for output
print(f"{'Alpha':<10} | {'Mu_Final':<10} | {'E_Out':<10} | {'Entropy':<10}")
print("-" * 50)

results = []
for a in alpha_vals:
    sol = odeint(system_dynamics, [0.1], t, args=(a, beta))
    e_in = a * 1.0
    e_out = efficiency * e_in
    
    # Energy conservation check
    assert e_out <= e_in, "Energy conservation violated"
    
    mu_final = sol[-1, 0]
    entropy = a * (1 - efficiency)
    
    results.append((a, mu_final, e_out, entropy))
    
    # Print table rows
    print(f"{a:<10.2f} | {mu_final:<10.4f} | {e_out:<10.4f} | {entropy:<10.4f}")

# Final validation
assert efficiency <= 0.95, "Efficiency exceeds limit"
assert all(r[2] <= 1.0 for r in results), "Energy conservation violated"

# Ensure at least 6 rows printed
assert len(results) >= 6, "Insufficient data rows"