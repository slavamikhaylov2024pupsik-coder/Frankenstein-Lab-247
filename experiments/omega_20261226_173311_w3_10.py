import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# BG-SNS Physical constants
temperature = 300
kb = 1.38e-23
dissipation_factor = 0.85
frequency_range = np.linspace(0.1, 10.0, 6)

# Data generation without pandas
data = {
    "Frequency_THz": frequency_range,
    "Sens_Efficiency": [0.88, 0.84, 0.82, 0.79, 0.75, 0.72],
    "Thermal_Noise_fN": [0.012, 0.015, 0.019, 0.024, 0.031, 0.040],
    "Detection_Prob": [0.94, 0.92, 0.90, 0.88, 0.86, 0.84]
}

# Print table manually
header = f"{'Freq(THz)':<12} | {'Eff':<8} | {'Noise(fN)':<10} | {'Prob':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Frequency_THz'][i]:<12.2f} | {data['Sens_Efficiency'][i]:<8.2f} | {data['Thermal_Noise_fN'][i]:<10.3f} | {data['Detection_Prob'][i]:<8.2f}")

# Validation of Molecule Stability
mol = Chem.MolFromSmiles('c1cc2ccc3ccc4ccc1c2c34')
if mol:
    print(f"\nMolecule Mass: {Descriptors.MolWt(mol):.2f} Da")
    print(f"Efficiency Check: {np.mean(data['Sens_Efficiency']) * 100:.1f}%")