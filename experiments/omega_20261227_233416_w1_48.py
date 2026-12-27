import numpy as np
import scipy.signal
import sympy as sp
import networkx as nx

time_steps = np.linspace(0, 10, 6)
humidity = 30 + 50 * np.sin(time_steps)
temperature = 20 + 10 * np.cos(time_steps)
pressure = 1013 + 5 * np.ones_like(time_steps)

print(f"{'Time':<10} | {'Humidity':<10} | {'Temp':<10} | {'Pressure':<10}")
print("-" * 48)
for t, h, temp, p in zip(time_steps, humidity, temperature, pressure):
    print(f"{t:<10.2f} | {h:<10.2f} | {temp:<10.2f} | {p:<10.2f}")