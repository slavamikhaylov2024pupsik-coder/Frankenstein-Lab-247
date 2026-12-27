import numpy as np
from scipy.integrate import odeint
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Валидация молекулярных компонентов деградации (RDKit)
smiles_list = [
    "CCO", # Этанол
    "CC(=O)O", # Уксусная кислота
    "CCCCCCCCCC" # Парафиновый углеводород
]

mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((s, mw, logp))

# 2. Моделирование параконсистентной динамики
def phase_oscillator_ode(y, t, k_deg, k_rec):
    A, nonA, E = y
    dA_dt = -k_deg * A * E + k_rec * nonA * (1.0 - E)
    dnonA_dt = k_deg * A * E - k_rec * nonA * (1.0 - E)
    dE_dt = 0.05 * k_deg * A * nonA - 0.02 * E 
    return [dA_dt, dnonA_dt, dE_dt]

t = np.linspace(0, 50, 100)
y0 = [0.9, 0.1, 0.5] 
sol = odeint(phase_oscillator_ode, y0, t, args=(0.3, 0.2))

# 3. Имитация нейроморфного управления (через NetworkX для гра