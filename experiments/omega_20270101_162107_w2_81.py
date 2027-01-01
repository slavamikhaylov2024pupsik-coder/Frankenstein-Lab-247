import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# E_in: Входящая энергия в мВт, E_out: Выходящая энергия, Eff: КПД
def calculate_system_efficiency(energy_in):
    # Моделирование потерь в CaWO4:Er эпитаксиальном слое
    thermal_loss_factor = 0.08  # 8% потерь
    conversion_efficiency = 0.89  # 89% эффективность преобразования
    energy_out = energy_in * conversion_efficiency * (1 - thermal_loss_factor)
    return energy_out, (energy_out / energy_in)

# Параметрический sweep (6 рядов)
data = []
for e_in in np.linspace(10, 100, 6):
    e_out, eff = calculate_system_efficiency(e_in)
    data.append([e_in, e_out, eff])

df = pd.DataFrame(data, columns=['E_in (mW)', 'E_out (mW)', 'Efficiency'])
print(df.to_string(index=False))

# SNN Spiking Node Verification (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [1.5, 2.0]
mon = SpikeMonitor(group)
run(100*ms)

# Molecule validation (CaWO4 SMILES-like representation)
mol = Chem.MolFromSmiles('[O-2].[O-2].[O-2].[O-2].[W+6].[Ca+2]')
if mol:
    print(f"\nMolecule valid: {Chem.MolToMolBlock(mol)[:50]}...")