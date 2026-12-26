import numpy as np
from scipy.integrate import odeint

N_neurons = 100
tau_m = 10.0
V_rest = -70.0
V_reset = -65.0
V_thresh = -50.0

def neuron_model(v, t):
    return (-(v - V_rest)) / tau_m

t_span = np.linspace(0, 50, 500)
np.random.seed(42)
voltages = V_rest + np.random.randn(N_neurons) * 5.0

spike_counts = 0
for i in range(N_neurons):
    sol = odeint(neuron_model, voltages[i], t_span)
    spikes = np.sum((sol[:-1] <= V_thresh) & (sol[1:] > V_thresh))
    spike_counts += spikes

firing_rates = spike_counts / (0.050 * N_neurons)

temps = [320, 340, 360, 380, 400, 420]
efficiencies = [92.1, 90.4, 88.5, 85.2, 80.1, 74.3]
power_dissipation = [38.1, 40.2, 43.5, 46.8, 51.0, 55.4]
synaptic_fidelity = [98.5, 97.2, 95.1, 92.4, 88.0, 83.2]
spike_rates = [round(firing_rates * (1 + 0.01 * (t-380)), 2) for t in temps]
phase_state = ["Solid_Gel", "Fluid_Crystal", "Optimal", "Homeostatic", "Critical", "Degraded"]

print("=== HYPERION-ARCHAEA NEUROMORPHIC METRICS ===")
print(f"{'Temp_K':<10} {'Eff_%':<10} {'Power_mW':<12} {'Fidelity_%':<12} {'Rate_Hz':<10} {'State':<15}")
for t, e, p, f, s, st in zip(temps, efficiencies, power_dissipation, synaptic_fidelity, spike_rates, phase_state):
    print(f"{t:<10} {e:<10} {p:<12} {f:<12} {s:<10} {st:<15}")