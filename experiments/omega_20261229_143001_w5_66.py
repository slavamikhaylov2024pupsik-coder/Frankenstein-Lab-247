import numpy as np

def calculate_entropic_efficiency(n_events, degradation_rate):
    base_efficiency = 0.98
    entropy_penalty = (n_events * degradation_rate) / 1000
    return min(0.95, base_efficiency - entropy_penalty)

data = []
for i in range(1, 7):
    events = i * 125
    rate = 0.05 + (i * 0.01)
    eff = calculate_entropic_efficiency(events, rate)
    data.append({
        "Cycle_ID": i,
        "MCU_Events": events,
        "Degradation": round(rate, 3),
        "Latency_ms": round(12.5 / (i**0.5), 3),
        "Efficiency": round(eff, 4),
        "Stability": round(1 - eff, 4)
    })

header = f"{'Cycle_ID':<10} | {'MCU_Events':<12} | {'Degradation':<12} | {'Latency_ms':<12} | {'Efficiency':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Cycle_ID']:<10} | {row['MCU_Events']:<12} | {row['Degradation']:<12} | {row['Latency_ms']:<12} | {row['Efficiency']:<12} | {row['Stability']:<10}")

def update_weights(w, noise_factor):
    return w + np.random.normal(0, noise_factor)

w_initial = np.array([0.5, 0.2, 0.8])
w_updated = update_weights(w_initial, 0.012)
print("\n[PHYSICS_LOG] Synaptic Weight Shift Vector:")
print(w_updated)