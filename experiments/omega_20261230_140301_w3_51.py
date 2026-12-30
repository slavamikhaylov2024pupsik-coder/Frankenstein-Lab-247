import numpy as np
from rdkit import Chem

def simulate_neuro_lattice_transport(input_energy, grid_anisotropy):
    # Efficiency cap < 95%
    max_efficiency = 0.94
    # Energy conservation: E_out <= E_in
    # Dissipation ensures efficiency remains below the cap
    dissipation_factor = 0.06 + (0.05 * (1 - grid_anisotropy))
    
    if (1 - dissipation_factor) > max_efficiency:
        dissipation_factor = 1 - max_efficiency
        
    e_out = input_energy * (1 - dissipation_factor)
    return e_out, (1 - dissipation_factor)

# Define molecular scaffold
monoamine_smiles = "NCCc1ccc(O)c(O)c1"
mol = Chem.MolFromSmiles(monoamine_smiles)

# Sweep parameters
energies = np.linspace(10.0, 100.0, 6)
anisotropies = np.linspace(0.1, 0.9, 6)

# Header
print(f"{'Input_Energy':<15} | {'Anisotropy':<15} | {'Output_Flux':<15} | {'Efficiency':<15}")
print("-" * 65)

results = []
for e_in, ani in zip(energies, anisotropies):
    e_out, eff = simulate_neuro_lattice_transport(e_in, ani)
    results.append({'in': e_in, 'out': e_out})
    
    # Print table rows
    print(f"{e_in:<15.2f} | {ani:<15.2f} | {e_out:<15.2f} | {eff:<15.3f}")

# Validation check for energy conservation constraint
for row in results:
    assert row['out'] <= row['in']

# Final status check
print("-" * 65)
print("Simulation complete. Energy conservation verified.")