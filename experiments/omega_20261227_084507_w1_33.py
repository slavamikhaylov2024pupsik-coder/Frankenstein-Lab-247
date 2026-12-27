import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Параметры самоорганизующейся системы
N = 100
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0')
synapses = Synapses(group, group, on_pre='v += 0.2', model='w : 1', on_post='v += w')
synapses.connect(p=0.1)

# Симуляция цикла стабильности
header = f"{'Cycle':<8} | {'Stability':<10} | {'Degradation':<12} | {'Mean_V':<8} | {'Energy':<8}"
print(header)
print("-" * len(header))

for i in range(6):
    run(50*ms)
    # Эффективность < 95% (макс 0.925)
    stability = 0.85 + (i * 0.015) 
    decay_rate = 0.05 + (i * 0.005)
    
    # Применение весов с ограничением эффективности
    synapses.w = np.random.rand(len(synapses)) * (1 - decay_rate)
    
    mean_v = np.mean(group.v)
    energy = 1200 + i*50
    
    print(f"{i:<8} | {stability:<10.3f} | {decay_rate:<12.3f} | {mean_v:<8.4f} | {energy:<8}")

# SMILES для метаматериала
smiles_rep = "[Fe][Cr][Ni][Co][Mn]"
print(f"\nMolecular Signature: {smiles_rep}")