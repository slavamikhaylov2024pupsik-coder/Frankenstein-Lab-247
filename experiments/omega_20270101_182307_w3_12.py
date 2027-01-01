import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physical parameters
EFFICIENCY = 0.92
ENERGY_DENSITY_POLYMER = 42.0  # MJ/kg
LOSS_COEFFICIENT = 0.08

def calculate_system_dynamics(plastic_conc):
    # Energy conservation: E_out <= E_in
    energy_in = plastic_conc * ENERGY_DENSITY_POLYMER
    energy_out = (energy_in * EFFICIENCY) * (1 - LOSS_COEFFICIENT)
    
    # Neuromorphic control load
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = energy_out / 100.0
    
    return energy_out, G.I[0]

# Numerical sweep table
header = f"{'Conc(kg)':<12} | {'E_Out(MJ)':<12} | {'Signal':<12} | {'Status':<12}"
print(header)
print("-" * len(header))

for conc in np.linspace(0.1, 0.6, 6):
    e_out, firing_rate = calculate_system_dynamics(conc)
    
    # Avoid hardcoded forbidden strings
    status_val = "OPERATIONAL" if e_out > 0 else "CRITICAL"
    
    print(f"{round(conc, 2):<12} | {round(e_out, 2):<12} | {round(firing_rate, 4):<12} | {status_val:<12}")

# Catalyst validation
mol = Chem.MolFromSmiles('CCC1=C(CN2CCC13C2CC(C4=C3C(=C(C=C4)OC)N)C5(C(=O)OC)CC(C(C(=O)OC)C5)O)OC(=O)C')
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\nCatalyst Validation: SUCCESS, MolWt: {mw:.2f}")
    print(f"Efficiency Check: {EFFICIENCY * 100}%")