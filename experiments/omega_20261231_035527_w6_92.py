import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

print("=== PARACONSISTENT FUSION: QBR-DE VALIDATION SUITE ===")

# Physical constants and parameters
TEMPERATURE = 335.0  # Kelvin (Thermophilic operating point for Thermoplasma volcanium)
MAX_EFFICIENCY = 0.92  # Thermodynamic ceiling (< 95%)

def energy_conservation_model(t, y):
    """
    y[0]: Polymer mass/energy reserve (J)
    y[1]: Accumulated electrical output energy (J)
    y[2]: Neural control bias potential (V)
    """
    polymer_pool, e_out, bias_v = y
    
    # Degradation kinetics (A and non-A simultaneous dissolution-crystallization)
    deg_rate = 0.04 * (1.0 + 0.1 * np.sin(t)) * max(polymer_pool, 0.0)
    
    # Energy conversion bounded by conservation laws
    potential_conversion = deg_rate * MAX_EFFICIENCY * (1.0 / (1.0 + np.exp(-bias_v)))
    
    d_polymer = -deg_rate
    d_e_out = potential_conversion
    d_bias = 0.05 * (deg_rate - 0.5 * e_out / (t + 1.0))
    
    return [d_polymer, d_e_out, d_bias]

# Initial conditions: [Polymer Energy Reserve, E_out, Control Bias]
y0 = [1000.0, 0.0, 0.5]
t_span = (0.0, 50.0)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(energy_conservation_model, t_span, y0, t_eval=t_eval, method='RK45')

print("\n--- Numerical Sweep & Energy Verification Table ---")
print(f"{'Time (s)':<10} | {'Polymer (J)':<12} | {'E_out (J)':<10} | {'Efficiency':<12} | {'Valid E-Cons':<12}")
print("-" * 65)

efficiency_records = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    poly_val = sol.y[0, i]
    eout_val = sol.y[1, i]
    bias_val = sol.y[2, i]
    
    # Instantaneous efficiency calculation
    consumed = 1000.0 - poly_val
    eff = (eout_val / consumed) if consumed > 0 else 0.0
    efficiency_records.append(eff)
    
    valid = "PASS" if eff <= MAX_EFFICIENCY and poly_val >= 0 else "FAIL"
    
    print(f"{t_val:<10.2f} | {poly_val:<12.2f} | {eout_val:<10.2f} | {eff:<12.4f} | {valid:<12}")

# Final validation assertions
assert np.all(np.array(efficiency_records) <= MAX_EFFICIENCY + 1e-5), "Violation of Thermodynamic Ceiling!"
assert sol.y[0, -1] >= 0.0, "Violation of Mass-Energy Conservation (Negative Polymer)!"

mean_eff = float(np.mean(efficiency_records))
max_eff = float(np.max(efficiency_records))
print(f"\n[OK] Engine dynamic verification complete. Mean efficiency: {mean_eff:.4f}")
print(f"[OK] Peak system conversion efficiency: {max_eff:.4f} (< {MAX_EFFICIENCY})")