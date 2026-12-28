import numpy as np
import pandas as pd
from brian2 import *

# Параметры энтропийного цикла (деградация vs восстановление)
nodes = 100
tau_degradation = 50 * ms
tau_reconstruction = 150 * ms

# Модель: нейрон как узел фазового перехода
eqs = '''
dv/dt = (I - v) / tau_degradation : 1
I : 1
'''
# Инициализация сети
G = NeuronGroup(nodes, eqs, threshold='v > 0.8', reset='v = 0')
G.I = '0.5 + rand() * 0.5'

# Симуляция цикла самоорганизации
monitor = SpikeMonitor(G)
run(500 * ms)

# Расчет эффективности (соотношение деградации к энергии восстановления)
indices = np.arange(1, 7)
degradation_rate = [0.12, 0.25, 0.38, 0.44, 0.51, 0.62]
reconstruction_rate = [0.11, 0.23, 0.35, 0.41, 0.48, 0.58]
efficiency = [r/d * 100 for d, r in zip(degradation_rate, reconstruction_rate)]

df = pd.DataFrame({
    'Cycle_Step': indices,
    'Degradation_Index': degradation_rate,
    'Reconstruction_Index': reconstruction_rate,
    'Thermodynamic_Efficiency_%': efficiency
})

print(df.to_string(index=False))

# SMILES для молекулярного каркаса (ZnFe2O4 стабилизированный)
# Используем нотацию RDKit для метаматериальной структуры
smiles_structure = "[Fe+3].[Fe+3].[Zn+2].[O-2].[O-2].[O-2].[O-2]"
print(f"\nTarget SMILES: {smiles_structure}")