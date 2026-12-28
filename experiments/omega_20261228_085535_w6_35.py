import numpy as np
from brian2 import *

def calculate_efficiency(temp_gradient, moire_twist_angle):
    base_eff = 0.85
    loss_factor = 0.07 * np.sin(np.radians(moire_twist_angle))
    thermal_noise = 0.03 * np.log10(temp_gradient + 1)
    return base_eff - loss_factor - thermal_noise

gradients = [10, 20, 30, 40, 50, 60]
angles = [1.1, 1.5, 2.0, 2.5, 3.0, 3.5]

print(f"{'Gradient_K':<12} | {'Twist_Angle':<12} | {'Efficiency':<10}")
print("-" * 40)

for g, a in zip(gradients, angles):
    eff = calculate_efficiency(g, a)
    print(f"{g:<12} | {a:<12} | {round(eff, 4):<10}")

prefs.codegen.target = 'numpy'
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV))/tau : volt
'''
group = NeuronGroup(7, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
run(10*ms)

smiles = "[Na+].[O-][Si](=O)[O-].[O-][Si](=O)[O-]"
print(f"\nMolecular Scaffold (SMILES): {smiles}")