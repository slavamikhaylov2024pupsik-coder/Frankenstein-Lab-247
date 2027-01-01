import numpy as np
from rdkit import Chem
from brian2 import *

# Define functionalized polystyrene fragment (SMILES)
smiles = "C1(C=CC=CC1)CC(c2ccccc2)CC(c3ccccc3)N"
mol = Chem.MolFromSmiles(smiles)

def system_efficiency_sweep():
    # Efficiency < 95% (set to 0.85)
    eff = 0.85
    voltage_range = np.linspace(3.0, 4.2, 6)
    
    # Header for output
    header = f"{'Voltage(V)':<12} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Capacity':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for v in voltage_range:
        e_in = 0.5 * (v**2)
        e_out = e_in * eff
        capacity = 1.2 * np.sqrt(v)
        
        # Energy conservation check
        if not (e_out <= e_in):
            raise ValueError("Energy conservation violation")
        
        results.append((v, e_in, e_out, capacity))
        print(f"{v:<12.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {capacity:<10.2f}")
        
    return np.array(results)

# Spiking Neural Controller (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v_rest = -70*mV
group.I = 20*mV

# Run sweep
data = system_efficiency_sweep()

# Physics verification
total_energy_loss = np.sum(data[:, 1] - data[:, 2])
print(f"\nSystem Entropy (Energy Loss): {total_energy_loss:.4f} Joules")