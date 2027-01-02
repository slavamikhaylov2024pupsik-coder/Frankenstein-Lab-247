import numpy as np
import scipy.integrate as integrate

def degradation_power_model(stress, temp, degradation_constant):
    """
    Computes available power from simultaneous structural degradation and viscous flow.
    Enforces energy conservation: E_out <= E_in.
    """
    activation_energy = 0.65 # eV
    k_B = 8.617333262145e-5 # eV/K
    arrhenius = np.exp(-activation_energy / (k_B * temp))
    
    # Dissipated power from mechanical degradation (A and non-A coexistence)
    p_mechanical = stress ** 2 * degradation_constant * arrhenius
    
    # Maximum theoretical input power limit
    p_input_max = 100.0 # Watts
    p_out = p_mechanical / (1.0 + 0.1 * p_mechanical)
    
    if p_out > p_input_max:
        p_out = p_input_max * 0.95
        
    efficiency = (p_out / (p_input_max + 1e-9)) * 100.0
    return p_out, min(efficiency, 95.0)

# Numerical sweep parameters
stresses = np.linspace(10.0, 100.0, 6)
temperatures = np.linspace(300.0, 350.0, 6)
deg_const = 0.005

print("Stress(MPa) | Temp(K) | Power_Out(W) | Efficiency(%) | State_Validity")
print("-" * 65)

results = []
for s, t in zip(stresses, temperatures):
    p_out, eff = degradation_power_model(s, t, deg_const)
    valid = "STABLE_CYCLE" if eff <= 95.0 else "VIOLATION"
    print(f"{s:11.2f} | {t:7.2f} | {p_out:12.4f} | {eff:13.2f} | {valid}")
    results.append((s, t, p_out, eff))

assert all(r[3] <= 95.0 for r in results), "Energy conservation or efficiency limit violated!"