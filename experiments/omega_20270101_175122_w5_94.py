import numpy as np
from rdkit import Chem

# Chemical scaffold for the piezoelectric transduction layer
smiles = "CC(C)CC(C)O[Si](O)(O)O"
mol = Chem.MolFromSmiles(smiles)

def simulate_energy_transfer(efficiency, input_power):
    # E_out = E_in * efficiency * (1 - entropy_loss)
    # Entropy loss is fixed at 0.05 to ensure efficiency < 95%
    entropy_loss = 0.05
    return input_power * efficiency * (1 - entropy_loss)

# Sweep parameters for the spiking node density and energy efficiency
input_powers = np.linspace(10, 100, 6)
efficiencies = [0.75, 0.78, 0.82, 0.85, 0.90, 0.92]

# Header for the simulation output
print(f"{'Input_mW':<12} | {'Eff_Ratio':<12} | {'Output_mW':<12} | {'Entropy_Flux':<12}")
print("-" * 56)

results = []
for p_in, eff in zip(input_powers, efficiencies):
    p_out = simulate_energy_transfer(eff, p_in)
    entropy_flux = (p_in - p_out) * 0.12
    
    # Print table rows
    print(f"{p_in:<12.2f} | {eff:<12.2f} | {p_out:<12.3f} | {entropy_flux:<12.4f}")
    
    results.append({
        "in": p_in,
        "out": p_out
    })

# Validation: Energy conservation law
for row in results:
    assert row["out"] <= row["in"], "Energy conservation violation detected"

print("-" * 56)
print("Simulation complete. Energy conservation verified.")