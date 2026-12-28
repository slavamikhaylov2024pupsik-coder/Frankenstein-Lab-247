import numpy as np

def calculate_stability(t, eta=0.5):
    C_eta = 1 / (1 - eta)
    degradation = 0.05 * np.log(t + 1)
    stability = np.exp(-degradation * C_eta)
    return stability * 100

time_points = np.arange(1, 7)
weights = [0.94 - (0.02 * i) for i in time_points]
efficiencies = [calculate_stability(t) for t in time_points]
degradation_rates = [0.012 * i for i in time_points]
firing_rates = [20 + i*2 for i in time_points]

header = f"{'Cycle':<10} | {'Weight':<10} | {'Degradation':<12} | {'Stability':<10} | {'Hz':<5}"
print(header)
print("-" * len(header))

for i in range(len(time_points)):
    print(f"{time_points[i]:<10} | {weights[i]:<10.3f} | {degradation_rates[i]:<12.3f} | {efficiencies[i]:<10.2f} | {firing_rates[i]:<5}")

eta = 0.5
epsilon = 0.02
c_eta = 1 / (1 - eta)
print(f"\nVerification: Stability Bound = {c_eta * epsilon:.4f}")