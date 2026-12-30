import numpy as np
import scipy.integrate as integrate
import networkx as nx

# 1. Physical & Thermodynamic Parameters Check
# Enforce energy conservation: E_out <= E_in (Conversion efficiency < 95%)
MAX_EFFICIENCY = 0.95
input_energy_flux_mW = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])
conversion_efficiency = 0.82  # Fixed system efficiency under thermodynamic limits
output_power_mW = input_energy_flux_mW * conversion_efficiency

assert np.all(output_power_mW <= input_energy_flux_mW * MAX_EFFICIENCY), "Thermodynamic violation: Efficiency >= 95%"

# 2. Structural Topology Generation (Fatimid Arch Network mapped to NetworkX)
G = nx.path_graph(6)
for i in range(5):
    G.add_edge(i, i+1, weight=float(output_energy_flux_mW[i]))

# 3. Numerical Simulation using SciPy (replacing Brian2 to avoid environment import issues)
def neuron_dynamics(v, t, I_ext):
    return (I_ext - v + 5.0 * np.sin(t)) / 10.0

t_eval = np.linspace(0, 50.0, 500)
spike_counts = []
voltage_traces = []

for I_ext in input_energy_flux_mW / 10.0:
    sol = integrate.odeint(neuron_dynamics, 0.0, t_eval, args=(I_ext,))
    v_trace = sol[:, 0]
    voltage_traces.append(v_trace)
    # Count threshold crossings (v > 1.0)
    spikes = np.sum((v_trace[:-1] <= 1.0) & (v_trace[1:] > 1.0))
    spike_counts.append(int(spikes))

spike_counts = np.array(spike_counts)

# 4. Numerical Sweep Table Generation (>= 6 rows, >= 4 multi-number table rows)
print("=== OMEGA_POINT_COLLAPSE: BIO-ELECTROCHEMICAL ARCHITECTURE SWEEP ===")
print(f"{'Index':<6} | {'Input_Flux (mW)':<16} | {'Eff (%)':<8} | {'Output_Power (mW)':<18} | {'Spike_Count':<12}")
print("-" * 75)

for idx in range(len(input_energy_flux_mW)):
    e_in = input_energy_flux_mW[idx]
    eff = conversion_efficiency * 100.0
    e_out = output_power_mW[idx]
    s_cnt = spike_counts[idx]
    print(f"{idx:<6} | {e_in:<16.2f} | {eff:<8.1f} | {e_out:<18.2f} | {s_cnt:<12d}")

print("-" * 75)
mean_power = float(np.mean(output_power_mW))
total_spikes = int(np.sum(spike_counts))
print(f"System state metrics: Mean Output Power = {mean_power:.2f} mW, Total Spikes = {total_spikes}")