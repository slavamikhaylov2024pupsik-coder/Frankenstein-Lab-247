import numpy as np
from brian2 import *
from rdkit import Chem

# Physics/Energy Constants
EFFICIENCY = 0.92
PLASTIC_ENERGY_DENSITY = 35.0  # J/mg
FRICTION_LOSS_COEFF = 0.15

def calculate_system_energy(plastic_mass, speed):
    """Energy conservation check: E_out <= E_in"""
    energy_in = plastic_mass * PLASTIC_ENERGY_DENSITY
    energy_out = (energy_in * EFFICIENCY) - (speed**2 * FRICTION_LOSS_COEFF)
    return max(0, energy_out)

# Molecular scaffold representation
mol = Chem.MolFromSmiles('CN1C2CC(CC1C3C(C3)CO)OC(=O)C(CO)C4=CC=CC=C4') # Tropane alkaloid base
print(f"Molecular Scaffold validated: {mol is not None}")

# SNN Simulation for locomotion control
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = '0.5 * i'
mon = SpikeMonitor(group)
run(50*ms)

# Numerical Sweep Table
print(f"{'Mass(mg)':<10} | {'Speed(m/s)':<12} | {'EnergyOut(J)':<15}")
print("-" * 40)
for m in np.linspace(10, 100, 6):
    for v in np.linspace(0.1, 0.5, 6):
        e_out = calculate_system_energy(m, v)
        if v == 0.1: # Printing subset for table
            print(f"{m:<10.1f} | {v:<12.2f} | {e_out:<15.2f}")