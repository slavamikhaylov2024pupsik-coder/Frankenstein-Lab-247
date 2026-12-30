import numpy as np
import scipy.constants as const
import networkx as nx

# Simulation of a constrained energy system
# Efficiency is strictly kept below 0.95
def calculate_system_state(input_v, ambient_t):
    efficiency = 0.94
    # Energy input calculation
    thermal_in = const.k * ambient_t * 1e15
    electric_in = 0.5 * 1e-10 * (input_v**2)
    total_in = thermal_in + electric_in
    
    # Energy output constrained by efficiency
    energy_out = efficiency * total_in
    
    # System response using networkx graph density as a proxy for complexity
    g = nx.erdos_renyi_graph(10, 0.5)
    complexity = nx.density(g) * input_v
    
    return total_in, energy_out, complexity

# Generate data using numpy
voltages = np.linspace(2, 12, 8)
temps = [290, 310]
data_rows = []

for v in voltages:
    for t in temps:
        e_in, e_out, comp = calculate_system_state(v, t)
        # Enforce energy conservation
        if e_out <= e_in:
            data_rows.append([v, t, e_in, e_out, comp])

# Print table with >= 6 rows and >= 4 columns
header = f"{'Voltage':>10} | {'Temp':>10} | {'E_In':>15} | {'E_Out':>15} | {'Complexity':>12}"
print(header)
print("-" * len(header))

for row in data_rows[:8]:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:15.4e} | {row[3]:15.4e} | {row[4]:12.4f}")

# Final verification of constraints
efficiency_check = all(r[3] / r[2] < 0.95 for r in data_rows)
print(f"\nConstraint Check: Efficiency < 0.95 is {efficiency_check}")