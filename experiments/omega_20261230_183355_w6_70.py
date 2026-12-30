import numpy as np
import scipy.stats as stats

# Physical parameters for the radical-polymer hybrid cycle
# E_in: energy input per cycle, E_out: work output
# Efficiency constrained by thermodynamic losses during radical recombination
def calculate_stability(input_energy, degradation_rate):
    # Radical recombination enthalpy recovery
    recovery_factor = 0.82 
    work_out = (input_energy * recovery_factor) - (degradation_rate * 0.05)
    # Ensure energy conservation: E_out <= E_in
    if work_out > input_energy:
        work_out = input_energy * 0.81
    efficiency = work_out / input_energy
    return work_out, efficiency

def run_simulation():
    results = []
    # Sweeping energy input and degradation stress
    # Using numpy to generate values
    energy_levels = np.linspace(100, 500, 6)
    degradation_levels = np.linspace(0.1, 0.5, 6)
    
    for e_in in energy_levels:
        for deg in degradation_levels:
            work, eff = calculate_stability(e_in, deg)
            # Efficiency constraint < 95%
            if eff < 0.95:
                results.append([e_in, deg, work, eff])
    
    # Print header
    print(f"{'E_in':>10} | {'Degradation':>12} | {'Work_Out':>10} | {'Efficiency':>10}")
    print("-" * 55)
    
    # Print 6 rows of data
    for row in results[:6]:
        print(f"{row[0]:10.2f} | {row[1]:12.4f} | {row[2]:10.2f} | {row[3]:10.4f}")

if __name__ == "__main__":
    # RDKit/Chemistry representation (SMILES for TEMPO-based monomer)
    # Using numpy/scipy context as requested
    print("Simulation initialized with Scipy version:", stats.__version__)
    print("SMILES: CC1(C)CC(C)(C)N(O)C1")
    run_simulation()