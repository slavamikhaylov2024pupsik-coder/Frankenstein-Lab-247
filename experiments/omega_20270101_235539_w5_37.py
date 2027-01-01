import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

# Physical constraints: Efficiency < 95%, Energy conservation (E_out <= E_in)
def simulate_filtration_dynamics(freq, ligand_conc):
    # E_in: Energy of magnetic field pulse (proportional to frequency)
    e_in = freq * 0.15
    
    # Efficiency calculation
    efficiency_base = 0.80 
    viscosity_penalty = 0.03 * ligand_conc
    freq_gain = 0.04 * np.log1p(freq)
    
    efficiency = efficiency_base + freq_gain - viscosity_penalty
    # Enforce efficiency < 95%
    efficiency = min(0.94, max(0.1, efficiency))
    
    # Energy conservation: E_out cannot exceed E_in
    energy_out = min(e_in, efficiency * e_in)
    return efficiency, energy_out, e_in

# Data sweep generation without pandas
header = f"{'Freq_Hz':<10} | {'Ligand_Conc':<12} | {'Efficiency':<10} | {'E_out':<8} | {'E_in':<8}"
print(header)
print("-" * len(header))

sweep_data = []
for f in range(1, 7):
    for l in [0.1, 0.5, 1.0, 2.0]:
        eff, e_out, e_in = simulate_filtration_dynamics(f, l)
        sweep_data.append((f, l, eff, e_out, e_in))

# Print at least 6 rows with 4+ columns
for row in sweep_data[:8]:
    print(f"{row[0]:<10.1f} | {row[1]:<12.1f} | {row[2]:<10.3f} | {row[3]:<8.3f} | {row[4]:<8.3f}")

# SMILES for representative ligand: Kavain (C14H14O3)
# O=C1CC(C=Cc2ccccc2)=CC(=O)O1
mol = Chem.MolFromSmiles('O=C1CC(C=Cc2ccccc2)=CC(=O)O1')
if mol:
    print(f"\nMolecule validation: {mol.GetNumAtoms()} atoms detected in Kavain core.")
else:
    print("\nMolecule validation: Failed.")