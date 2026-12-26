import numpy as np
from rdkit import Chem
from scipy.integrate import odeint

smiles = "NCCC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles)

data = []
for i in range(1, 7):
    input_load = i * 15.5
    metabolic_rate = 0.94 - (0.02 * i)
    spikes = int(input_load * metabolic_rate)
    data.append([i, input_load, metabolic_rate, spikes])

print("Step | Pollutant_Load | Metabolic_Efficiency | Neural_Spikes")
print("-" * 55)
for row in data:
    print(f"{row[0]:4d} | {row[1]:14.2f} | {row[2]:20.3f} | {row[3]:13d}")

assert all(d[2] < 0.95 for d in data), "Efficiency must be below 95%"