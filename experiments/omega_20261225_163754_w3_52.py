import numpy as np

# Simulation of BMFR (Bio-Meta-Photo-Reactor) efficiency and transition
# Efficiency follows a non-linear decay due to entropy constraints (Conservation of Energy)

def simulate_bmfr_efficiency(temp_k, plant_ligand_density):
    # Constants
    k_boltzmann = 1.38e-23
    neel_temp = 320.0  # Transition point for FePSe3
    
    # Calculate energy coupling efficiency (non-linear phase transition model)
    # Efficiency is max near the Neel transition
    delta_t = abs(temp_k - neel_temp)
    efficiency = 0.94 * np.exp(-0.005 * delta_t) * (1 - 0.1 * (1 - plant_ligand_density))
    
    return max(0, min(0.94, efficiency))

# Scenario: Testing across temperature range
temps = np.linspace(280, 350, 5)
ligand_density = 0.85

print("BMFR Efficiency Simulation Table")
print("Temperature(K) | Coupling Efficiency")
for t in temps:
    eff = simulate_bmfr_efficiency(t, ligand_density)
    print(f"{t:.1f}           | {eff:.4f}")

# Energy Conservation Check
input_energy = 100.0
output_energy = input_energy * simulate_bmfr_efficiency(320.0, ligand_density)
print(f"\nEnergy Balance Check at Neel Point:")
print(f"Input: {input_energy}J, Output: {output_energy:.2f}J")
print(f"Conservation constraint met: {output_energy < input_energy}")