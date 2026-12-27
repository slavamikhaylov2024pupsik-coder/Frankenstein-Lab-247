import numpy as np
from rdkit import Chem

# Simulation of energy harvesting efficiency in MAPF device
def calculate_efficiency(frequency, pulse_amplitude):
    # Energy dissipation model based on viscous damping and magnetic resonance
    viscous_drag = 0.12 * frequency
    magnetic_coupling = 0.85 * (1 - np.exp(-pulse_amplitude / 5.0))
    # Return efficiency below 95%
    return (magnetic_coupling / (magnetic_coupling + viscous_drag + 0.05)) * 100

freqs = np.linspace(0.5, 8.0, 6)
amps = [2.0, 3.5, 4.0, 5.0, 6.5, 8.0]

# Print table header
print(f"{'Freq_Hz':<12} | {'Pulse_Amp_T':<12} | {'Efficiency_%':<12}")
print("-" * 42)

for f, a in zip(freqs, amps):
    eff = calculate_efficiency(f, a)
    print(f"{f:<12.2f} | {a:<12.2f} | {eff:<12.2f}")

# Represent the active polymer matrix segment as a SMILES string
# Poly(ethylene glycol) chain backbone with magnetite anchor point
mol = Chem.MolFromSmiles('O=C(OCC(O)CO)CC1=CC=CC=C1[Fe+3]')
print(f"\nCore Mechanism Molecular Scaffold SMILES: {Chem.MolToSmiles(mol)}")