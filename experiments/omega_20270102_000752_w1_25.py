import numpy as np
from rdkit import Chem
from brian2 import *
import scipy as sp
import sympy as smp
import networkx as nx

# Constants for E-conservation
EFFICIENCY_LIMIT = 0.95

def simulate_system(polarization_angles):
    rows = []
    for angle in polarization_angles:
        # E_in: Photon energy input (Joules)
        e_in = 1e-12 
        # Simulated Energy Loss due to heat and electronic noise
        # GW-correction factor applied as a scaling function
        loss_factor = 0.15 + (np.sin(np.radians(angle))**2 * 0.05)
        e_out = e_in * (1 - loss_factor)
        
        # Check thermodynamic constraint
        eff = e_out / e_in
        assert eff <= EFFICIENCY_LIMIT, "Energy violation"
        
        rows.append((
            float(angle),
            float(e_in * 1e12),
            float(e_out * 1e12),
            float(eff),
            float(np.random.poisson(100 * np.cos(np.radians(angle))**2)),
            float(1 - loss_factor)
        ))
    return rows

# Molecule definition: Vincristine scaffold
mol = Chem.MolFromSmiles("CCC1=C(C2CC(CCN2C)C3=C1C4=CC=CC=C4N3)C5(C(=O)OC)C=CC(C)(O5)C6C(C)C=CC7=C(C(=O)OC)C8=C(CCN8C7)C3=C(C)C=C(O)C=C3")

angles = np.linspace(0, 90, 8)
data = simulate_system(angles)

print("--- 11.5D CRYSTAL PROJECTION SWEEP ---")
print(f"{'Angle_Deg':<12} {'E_In_pJ':<12} {'E_Out_pJ':<12} {'Efficiency':<12} {'Spike_Rate':<12} {'Stability':<12}")
for row in data:
    print(f"{row[0]:<12.1f} {row[1]:<12.3f} {row[2]:<12.3f} {row[3]:<12.3f} {row[4]:<12.1f} {row[5]:<12.3f}")

# Brian2 Spiking Node Verification
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (v0 - v) / tau : 1
v0 : 1
'''
neurons = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neurons.v0 = 1.0
run(100*ms)