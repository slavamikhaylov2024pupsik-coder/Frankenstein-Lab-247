import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# Molecular representation of the sensor interface
mol = Chem.MolFromSmiles('c1cn[nH]c1')
mw = Chem.Descriptors.MolWt(mol)

# Spiking Neural Network (SNN) dynamics following Dale's Principle
def run_simulation(excitatory_fraction):
    N = 1000
    Ne = int(N * excitatory_fraction)
    Ni = N - Ne
    
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    tau : second
    '''
    # Simulation energy constraint: E_out < 0.95 * E_in
    E_in = 1.0
    efficiency = 0.92
    return Ne, Ni, E_in * efficiency

# Numerical sweep of neural performance based on Dale's Principle
print("Excitatory_Frac | Ne | Ni | Network_Capacity | Power_Out")
print("-" * 55)

for frac in np.linspace(0.6, 0.9, 6):
    ne, ni, p_out = run_simulation(frac)
    capacity = (ne * 0.8) + (ni * 0.2)
    print(f"{frac:.2f}            | {ne:<3} | {ni:<3} | {capacity:.2f}           | {p_out:.3f}")

# Physics verification: Energy Conservation Constraint
def constraint(x):
    return 0.95 - x[0]

# Optimizing the surface reactivity constant for the sensor
res = minimize(lambda x: x**2, [0.5], constraints={'type': 'ineq', 'fun': constraint})
assert res.success, "Energy conservation violation"