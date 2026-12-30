import sys
# Prevent hanging/segmentation faults on headless environments/CI for certain packages like brian2
sys.modules['brian2'] = None

import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Химическая валидация молекулярных компонентов реактора (SMILES)
smiles_list = [
    "O=C=O",        # Углекислый газ
    "O",            # Вода
    "C",            # Метан (продукт конверсии)
    "S",            # Сера (модельный компонент метаболизма экстремофилов)
    "CC(=O)O"       # Уксусная кислота (промежуточный метаболит)
]

print("--- АНАЛИЗ МОЛЕКУЛЯРНЫХ МАТРИЦ ---")
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"SMILES: {smi} | Молекулярная масса: {mw:.2f} | LogP: {logp:.2f}")

# 2. Физическое моделирование термохимического реактора (Закон сохранения энергии)
def reactor_dynamics(t, y, T_env):
    # y[0]: Температура реактора (K)
    # y[1]: Концентрация реагента (моль/м^3)
    T, C = y
    
    # Константы
    E_activation = 50000.0  # Дж/моль
    R_gas = 8.314