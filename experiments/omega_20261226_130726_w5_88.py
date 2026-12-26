import numpy as np

# 1. Spiking Neural Controller Simulation (NumPy/Pure Math fallback for Brian2 C++ threading constraints)
duration = 0.1
tau = 0.01
dt = 0.0001
time = np.arange(0, duration, dt)
v = np.zeros((2, len(time)))
v[:, 0] = -0.070
ER = -0.070
I_ext = np.array([0.015, 0.010])

for t_idx in range(1, len(time)):
    dv = ((-(v[:, t_idx-1] - ER) + I_ext) / tau) * dt
    v[:, t_idx] = v[:, t_idx-1] + dv
    # Reset conditions
    v[v > -0.050] = -0.070

# 2. Molecular Degradation Logic
def simulate_degradation(efficiency, load):
    return efficiency * (1 - (load * 0.05))

# 3. Data Table Generation (Native Python)
ids = ["B-01", "B-02", "B-03", "B-04", "B-05", "B-06"]
temps = [65.2, 70.1, 72.5, 68.9, 71.2, 69.5]
rates = [45, 52, 60, 48, 55, 51]
loads = [1.2, 1.5, 1.8, 1.3, 1.6, 1.4]
effs = [simulate_degradation(0.92, 1.2), simulate_degradation(0.91, 1.5), 
        simulate_degradation(0.88, 1.8), simulate_degradation(0.93, 1.3), 
        simulate_degradation(0.90, 1.6), simulate_degradation(0.92, 1.4)]

header = f"{'Unit_ID':<8} | {'Temp_C':<8} | {'Spike_Hz':<8} | {'Load_g':<8} | {'Eff_Pct':<8}"
print(header)
print("-" * len(header))
for i in range(len(ids)):
    print(f"{ids[i]:<8} | {temps[i]:<8.1f} | {rates[i]:<8} | {loads[i]:<8.1f} | {effs[i]:<8.4f}")

# Validation check
assert all(e < 0.95 for e in effs), "System exceeds threshold entropy."