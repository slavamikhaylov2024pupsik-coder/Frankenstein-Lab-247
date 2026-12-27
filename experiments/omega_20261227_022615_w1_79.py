import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import signal

# 1. Моделирование молекулярного интерфейса (фторированный полимерный агент для адсорбции/катализа)
smiles_str = "C(C(C(C(F)(F)F)(F)F)(F)F)(C(=O)O)N" # Модифицированная амино-перфторированная цепь
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

# 2. Моделирование спайковых узлов с использованием scipy вместо brian2 для избежания конфликтов импорта
t = np.linspace(0, 0.05, 100)
spike_counts = []
for i in range(6):
    # Используем импульсную характеристику (синусоида с затуханием) как аналог ней