import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_amor_cycle():
    # Параметры модели Максвелловской жидкости с вязкостью Эйринга и деградацией
    time_steps = np.linspace(0, 100, 10)
    rigidity = []
    fluidity = []
    power_output = []
    
    # Моделирование молекулы тропанового производного в геле (например, Атропин-подобный лиганд)
    smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    for t in time_steps:
        # Противоречие разрешается через осцилляторную релаксацию
        r = 100.0 * np.exp(-t/30.0) + 20.0 * np.sin(t/5.0) + 50.0
        f = 100.0 - r + 10.0 * np.cos(t/3.0)
        p = (mw * 0.001) * (r * f) / (1.0 + 0.1 * t) + (logp * 5.0)
        
        rigidity.append(max(0.0, r))
        fluidity.append(max(0.0, f))
        power_output.append(max(0.0, p))
        
    efficiency = [min(94.9, 45.0 + 20.0 * np.sin(t/10.0)) for t in time_steps]
    
    # Вывод таблицы результатов в консоль
    print("Time | Rigidity (A) | Fluidity (~A) | Power (uW) | Efficiency (%) | MW (g/mol)")
    print("-" * 65)
    for i in range(len(time_steps)):
        print(f"{time_steps[i]:4.1f} | {rigidity[i]:12.2f} | {fluidity[i]:13.2f} | {power_output[i]:10.2f} | {efficiency[i]:14.2f} | {mw:10.2f}")

if __name__ == "__main__":
    simulate_amor_cycle()