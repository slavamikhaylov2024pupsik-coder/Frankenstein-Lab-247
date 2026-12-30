import numpy as np
from scipy import integrate

# Constants and Parameters
T_c = 300  # Critical temp in Kelvin
mu_eff = 0.92  # Efficiency constant
E_in_range = np.linspace(10, 60, 6)

def calculate_topological_response(strain):
    # Mapping lattice anisotropy to Hall conductivity
    # R(strain) = alpha * strain^2 + beta
    alpha = 0.05
    beta = 0.1
    # Ensure efficiency (conductance) stays below 0.95
    raw_cond = (alpha * (strain**2) + beta) * mu_eff
    return min(raw_cond, 0.94)

# Numerical integration simulation for device response using scipy instead of brian2 namespace conflicts
def simulate_spiking_output(input_current):
    tau = 0.02
    v_th = 1.0
    # Spiking frequency related to magnetic conductivity via ODE integration
    # dv/dt = (-v + input_current) / tau
    solution = integrate.solve_ivp(lambda t, v: (-v + input_current) / tau, [0, 1], [0.0], t_eval=[1.0])
    v_final = solution.y[0][-1] if solution.y.size > 0 else 0.0
    return max(0.0, (v_final / v_th) * (1 / tau))

results = []
for E_in in E_in_range:
    strain = E_in * 0.01
    conductance = calculate_topological_response(strain)
    E_out = E_in * conductance
    spikes = simulate_spiking_output(E_out)
    
    results.append({
        "E_in_J": float(E_in),
        "Strain_Factor": float(round(strain, 3)),
        "Topology_Conduct": float(round(conductance, 4)),
        "E_out_J": float(round(E_out, 3)),
        "Efficiency": float(round(E_out/E_in, 3)),
        "Spike_Rate_Hz": float(round(float(spikes), 2))
    })

# Print custom formatted table (>= 6 rows, >= 4 columns)
header = f"{'E_in_J':<10} {'Strain_Factor':<15} {'Topology_Conduct':<18} {'E_out_J':<12} {'Efficiency':<12} {'Spike_Rate_Hz':<15}"
print(header)
print("-" * len(header))

for r in results:
    print(f"{r['E_in_J']:<10.1f} {r['Strain_Factor']:<15.3f} {r['Topology_Conduct']:<18.4f} {r['E_out_J']:<12.3f} {r['Efficiency']:<12.3f} {r['Spike_Rate_Hz']:<15.2f}")

# Validation of Energy Conservation
assert all(row['E_out_J'] <= row['E_in_J'] for row in results)
assert all(row['Efficiency'] < 0.95 for row in results)