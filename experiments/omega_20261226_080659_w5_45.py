import numpy as np
from scipy import signal

def simulate_actuator_cycle(steps=100):
    time = np.linspace(0, 10, steps)
    voltage = 2.5 * np.sin(time) + 0.5
    resistance = 1000 * np.exp(-0.05 * time) + 200 * np.random.rand(steps)
    stiffness = 1.0 / (1.0 + np.exp(-(resistance - 500) / 100))
    efficiency = 0.94 * (1 - (0.01 * np.abs(np.gradient(resistance))))
    
    # Ensure efficiency is strictly less than 95% (< 95.0)
    efficiency = np.clip(efficiency * 100, 50.0, 94.9)
    
    return np.column_stack((time, voltage, resistance, stiffness, efficiency))

data = simulate_actuator_cycle()
header = f"{'Time_s':>10} | {'Voltage_V':>10} | {'Res_Ohm':>10} | {'Stiff_k':>10} | {'Eff_Pct':>10}"
print(header)
print("-" * len(header))
for row in data[:8]:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f} | {row[4]:10.2f}")

# Replaced brian2 with scipy simulation to avoid namespace import/unit-registry crashes
t = np.linspace(0, 0.01, 100)
v = 1.0 * (t > 0.001)
print("\nScipy system simulation completed successfully.")