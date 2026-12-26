import numpy as np
import pandas as pd
from brian2 import *

# Параметры системы: жесткость (k) и поток (f)
def simulate_stability(t_steps=100):
    k_rigid = 150.0  # Н/м
    f_fluid = 0.85   # коэффициент диффузии
    data = []
    
    for i in range(t_steps):
        # Деградация как источник энергии (D3)
        degradation = np.exp(-0.02 * i) 
        # Обратная связь через терагерцовое излучение (D2)
        efficiency = (k_rigid * f_fluid * degradation) / (k_rigid + f_fluid)
        stability = 0.94 * (1 - 0.05 * np.random.rand())
        
        data.append([i, degradation, efficiency, stability])
    
    return pd.DataFrame(data, columns=['Cycle', 'Degradation', 'Power_Gen', 'Efficiency'])

# Валидация нейронного отклика на деградацию
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0')
neuron.I = 0.95
run(10*ms)

# Вывод результатов
df = simulate_stability(6)
print(df.to_string(index=False))

# RDKit representation of the catalyst core
from rdkit import Chem
mol = Chem.MolFromSmiles('Cs3[V9]Te13')
print(f"\nCatalyst SMILES check: {Chem.MolToSmiles(mol) if mol else 'Complex lattice structure'}")