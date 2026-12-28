import numpy as np
import pandas as pd
from brian2 import *

# Параметры устройства: Hepta-Moiré-Converter
# Эффективность преобразования (Efficiency < 95%)
# Расчет на основе закона сохранения энергии с учетом потерь на 7-кратную симметрию
def calculate_efficiency(temp_gradient, moire_twist_angle):
    base_eff = 0.85
    loss_factor = 0.07 * np.sin(np.radians(moire_twist_angle))
    thermal_noise = 0.03 * np.log10(temp_gradient + 1)
    return base_eff - loss_factor - thermal_noise

gradients = [10, 20, 30, 40, 50, 60]
angles = [1.1, 1.5, 2.0, 2.5, 3.0, 3.5]
results = []

for g, a in zip(gradients, angles):
    eff = calculate_efficiency(g, a)
    results.append({'Gradient_K': g, 'Twist_Angle': a, 'Efficiency': round(eff, 4)})

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Спиковая нейронная сеть для управления потоком (brian2 structure)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (I_ext + I_syn)/nS)/tau : volt
I_syn = w * sum(delta(t - t_spike)) : amp
'''
group = NeuronGroup(7, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
mon = SpikeMonitor(group)
run(100*ms)

# SMILES representation for the silicate glass modifier matrix
# Sodium-bridged silicate cluster
smiles = "[Na+].[O-][Si](=O)[O-].[O-][Si](=O)[O-]"
print(f"\nMolecular Scaffold (SMILES): {smiles}")