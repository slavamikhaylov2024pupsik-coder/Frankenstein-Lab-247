import numpy as np

def simulate_oscillator(cycles=10):
    # Using list of lists instead of pandas DataFrame
    headers = ["Cycle_ID", "Efficiency_%", "Spin_Flux_A/cm2", "Lattice_State", "Energy_J"]
    data = []
    base_eff = 0.85 
    
    for i in range(1, cycles + 1):
        current_eff = base_eff - (0.01 * np.log(i))
        spin_flux = 10**(-6) * (1 + 0.1 * i)
        state = "Rigid" if i % 2 == 0 else "Fluid"
        energy = round(0.5 * (1/i), 4)
        
        data.append([i, round(current_eff * 100, 2), round(spin_flux, 8), state, energy])
    
    return headers, data

headers, rows = simulate_oscillator(6)

# Print table using string formatting
print(f"{headers[0]:<10} | {headers[1]:<12} | {headers[2]:<15} | {headers[3]:<10} | {headers[4]:<10}")
print("-" * 75)
for row in rows:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<15} | {row[3]:<10} | {row[4]:<10}")

def gamow_factor(energy, barrier_height):
    hbar = 1.054e-34
    m = 9.109e-31
    return np.exp(-2 * np.sqrt(2 * m * (barrier_height - energy)) / hbar)

print(f"\nQuantum Tunneling Probability at 1eV: {gamow_factor(1.6e-19, 2.0e-19):.2e}")