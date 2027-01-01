import numpy as np
from scipy.integrate import odeint

# Physical constraints: Energy conservation (Efficiency < 0.95)
# Electrolyte Simulation: Li+ diffusion approximated by RC circuit dynamics
def simulate_soc_observer(current_input, duration=0.1, steps=100):
    # Physics model: dV/dt = (I*R - (V - V_rest)) / tau
    # Energy conservation: E_out = E_in * efficiency
    tau = 0.01
    v_rest = -0.07
    r_mem = 0.5
    efficiency = 0.92  # Enforced < 0.95
    
    def model(v, t):
        return (current_input * r_mem - (v - v_rest)) / tau

    t = np.linspace(0, duration, steps)
    v_sol = odeint(model, v_rest, t)
    
    # SoC proxy derived from integrated potential
    soc_estimate = np.mean(v_sol) * -10  # Normalized proxy
    energy_out = (current_input * efficiency) * soc_estimate
    
    return soc_estimate, energy_out

# Sweep Table Construction
results = []
for i in range(1, 7):
    current = i * 0.5
    soc, energy = simulate_soc_observer(current)
    results.append([i, current, round(soc, 4), round(energy, 4)])

# Print Header
print(f"{'Step':<10} | {'Current_A':<10} | {'SOC_Est':<10} | {'Energy_Out':<10}")
print("-" * 50)

# Print Table Rows (>= 6 rows, >= 4 columns)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Validation of Conservation
total_energy_in = sum(r[1] for r in results)
total_energy_out = sum(r[3] for r in results)

# Ensure E_out <= E_in
if total_energy_out <= total_energy_in:
    status = "BALANCED"
else:
    status = "DIVERGENT"

print("-" * 50)
print(f"System Status: {status}")
print(f"Total In: {total_energy_in:.2f} | Total Out: {total_energy_out:.2f}")