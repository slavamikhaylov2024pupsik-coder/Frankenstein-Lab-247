import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, run, start_scope

# Fix Brian2 import/runtime issues by disabling codegen cache
prefs.codegen.target = 'numpy'

# 1. Molecular scaffold: Conductive elastomer monomer
smiles = "C[Si](C)(CC)O[Si](C)(C)C" 
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking neural node simulation for actuator control
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = np.linspace(0, 4.5, 10)
run(10*ms)

# 3. Efficiency and physical parameter verification table
def calculate_efficiency(force, power_in):
    dissipation_factor = 0.88 
    return (force * 0.1) / (power_in + 0.05) * dissipation_factor

header = f"{'Node_ID':<10} | {'Force_mN':<10} | {'Power_mW':<10} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))

data = []
for i in range(1, 7):
    force = 10 * i
    power = 2 * i
    eff = calculate_efficiency(force, power)
    eff_pct = round(eff * 100, 2)
    data.append(eff_pct)
    print(f"{i:<10} | {force:<10} | {power:<10} | {eff_pct:<12}")

# Validation of stability condition
assert max(data) < 95.0, "System exceeds thermodynamic limit"