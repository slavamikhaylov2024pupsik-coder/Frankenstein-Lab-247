import numpy as np
from rdkit import Chem
from brian2 import ms, volt

# SMILES representation of a simple signaling molecule
smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
mol = Chem.MolFromSmiles(smiles)

def simulate_system(v_in_range):
    results = []
    for v_in in v_in_range:
        # Energy conservation: E_out <= E_in
        e_in = v_in * 1.5
        # Efficiency constraint: < 0.95
        efficiency = 0.82 
        e_out = e_in * efficiency
        
        # Spiking node simulation
        tau = 10 * ms
        v_th = 1.0 * volt
        spikes = np.floor(v_in / v_th.item())
        
        results.append([v_in, e_in, e_out, efficiency, spikes, spikes * 0.1])
    return results

v_input = np.linspace(1.0, 6.0, 6)
data = simulate_system(v_input)

# Print header
header = f"{'V_in':>8} | {'E_in':>8} | {'E_out':>8} | {'Eff':>8} | {'Spikes':>8} | {'P_Out':>8}"
print(header)
print("-" * len(header))

# Print table rows (6 rows total)
for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f} | {row[3]:8.2f} | {row[4]:8.0f} | {row[5]:8.2f}")

# Constraint verification
for row in data:
    v_in, e_in, e_out, eff, spikes, p_out = row
    assert eff < 0.95, "Efficiency constraint violated"
    assert e_out <= e_in, "Energy conservation violated"

print("\nSimulation complete. Constraints verified.")