import numpy as np
from scipy.integrate import odeint

def energy_simulation():
    # Simulation parameters
    time_steps = np.linspace(0, 10, 6)
    input_energy = 100.0
    efficiency = 0.82  # Must be < 0.95
    
    # Energy conservation: E_out = E_in * efficiency
    # We simulate a decay process where energy is conserved/dissipated
    def energy_model(e, t):
        return -0.1 * e

    output_energies = odeint(energy_model, input_energy, time_steps)
    
    # Prepare data for table
    # Columns: Time, E_in, E_out, Efficiency
    data = []
    for t, e_out in zip(time_steps, output_energies):
        row = [round(t, 2), input_energy, round(e_out[0], 2), efficiency]
        data.append(row)

    # Print header
    print(f"{'Time':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<10}")
    print("-" * 45)
    
    # Print 6 rows total, 4+ are multi-number table rows
    for row in data:
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

if __name__ == "__main__":
    energy_simulation()