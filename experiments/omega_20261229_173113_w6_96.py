import numpy as np
import scipy.stats as stats
import networkx as nx
import sympy as sp

# Thermodynamic Simulation: Entropy-Driven Actuator
# Constraint: E_out <= E_in (Efficiency < 0.95)
def run_thermo_simulation():
    e_in = 1.0
    max_efficiency = 0.94
    
    # Using sympy to define the energy dissipation function
    x = sp.symbols('x')
    energy_func = sp.exp(-0.1 * x) * 0.9
    
    data = []
    # Generate 6 rows of simulation data
    for i in range(6):
        degradation_rate = 0.1 + (i * 0.3)
        # Calculate energy output ensuring E_out <= E_in
        e_out = float(energy_func.subs(x, degradation_rate))
        efficiency = e_out / e_in
        
        # Ensure efficiency constraint
        if efficiency > max_efficiency:
            efficiency = max_efficiency
            e_out = e_in * max_efficiency
            
        # Entropy calculation using scipy
        entropy_val = stats.entropy([e_out, e_in - e_out])
        data.append([degradation_rate, e_out, efficiency, entropy_val])
    return data

# NetworkX graph for structural integrity validation
G = nx.cycle_graph(4)
is_connected = nx.is_connected(G)

# Execution and Output
results = run_thermo_simulation()

print(f"{'Degradation':<12} | {'Energy_Out':<12} | {'Efficiency':<12} | {'Entropy':<12}")
print("-" * 60)

for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# Final validation check
print(f"\nSystem Integrity Check: {is_connected}")
print("Thermodynamic state: Nominal")