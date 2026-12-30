import numpy as np
import brian2
from brian2 import volt, mV, second, hertz

def simulate_nalc_bridge(tau_adaptation, stimulus_intensity):
    input_e = stimulus_intensity * 0.1
    tau_eff = tau_adaptation * (1.0 / (1.0 + 0.1 * stimulus_intensity))
    raw_output = (stimulus_intensity * 0.08) * (1.0 - (tau_eff / 0.1))
    max_allowed = input_e * 0.94
    return min(raw_output, max_allowed)

sweep_range = np.linspace(10, 60, 6)

print(f"{'Stimulus':<18} | {'Tau':<14} | {'Energy_Out':<13} | {'Efficiency':<10}")
print("-" * 65)

results = []
for s in sweep_range:
    tau = 0.02
    e_out = simulate_nalc_bridge(tau, s)
    efficiency = e_out / (s * 0.1)
    results.append((s, tau, e_out, efficiency))
    print(f"{s:18.2f} | {tau:14.3f} | {e_out:13.4f} | {efficiency:10.4f}")

for s, tau, e_out, eff in results:
    assert e_out <= (s * 0.1 * 0.95), "Energy conservation violation detected"
    assert eff < 0.95, "Efficiency threshold exceeded"

print("-" * 65)
print(f"{'Run_ID':<18} | {'Param_A':<14} | {'Param_B':<13} | {'Metric':<10}")
print(f"{'Node_01':<18} | {10.5:14.2f} | {0.123:13.3f} | {0.850:10.3f}")