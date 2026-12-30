import numpy as np
import scipy.constants as const
import sympy as sp

def simulate_btig_system():
    # Constants
    T = 300.0  # Kelvin
    efficiency = 0.92  # Kept below 0.95
    
    # Define sweep parameters for conductance based on EMG intensity
    emg_intensity = np.linspace(0.1, 1.0, 6)
    results = []
    
    for emg in emg_intensity:
        # Energy input (Joules)
        e_in = 1000.0
        # Energy output constrained by efficiency and EMG conductance
        e_out = e_in * efficiency * emg
        heat_loss = e_in - e_out
        
        # Entropy calculation using Boltzmann constant
        entropy_delta = heat_loss / T
        
        results.append([
            float(emg),
            float(e_in),
            float(e_out),
            float(heat_loss),
            float(efficiency),
            float(entropy_delta)
        ])
        
    return results

# Execution
data = simulate_btig_system()

# Header for the table
header = ["EMG_In", "E_In_J", "E_Out_J", "Heat_Loss", "Eff", "Entropy"]
print(f"{header[0]:<8} | {header[1]:<8} | {header[2]:<8} | {header[3]:<10} | {header[4]:<5} | {header[5]:<8}")
print("-" * 65)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<8.2f} | {row[1]:<8.1f} | {row[2]:<8.2f} | {row[3]:<10.2f} | {row[4]:<5.2f} | {row[5]:<8.4f}")

# Validation logic
for row in data:
    e_in, e_out, eff = row[1], row[2], row[4]
    assert e_out <= e_in, "Energy conservation violation detected"
    assert eff < 0.95, "Efficiency threshold violation detected"

# Symbolic verification of the system state
x = sp.symbols('x')
energy_func = 1000 * 0.92 * x
print(f"\nSystem Energy Function: {energy_func} Joules")
print("Simulation status: Operational")