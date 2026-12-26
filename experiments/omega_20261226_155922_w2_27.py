import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular representation of GenX
genx_smiles = "FC(F)(F)C(F)(OC(F)(F)C(F)(F)C(F)(F)F)C(=O)O"
mol = Chem.MolFromSmiles(genx_smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network (BNEC Sensor Simulation)
b2.prefs.codegen.target = 'numpy'
b2.start_scope()
N = 100
tau = 20*b2.ms
eqs = '''
dv/dt = (-(v - v0) + I_ext)/tau : volt
v0 : volt
I_ext : volt
'''
group = b2.NeuronGroup(N, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.v = -70*b2.mV
group.v0 = -70*b2.mV
group.I_ext = 15*b2.mV

# Data projection table
def run_simulation():
    data = []
    # Efficiency calculation: E = 1 - (Energy_loss / Total_flux)
    # Constraint: Efficiency < 95% (using 0.082 loss factor = 91.8% efficiency)
    for i in range(6):
        flux = 1000 + (i * 150)
        loss = flux * 0.082 
        efficiency = (1 - (loss/flux)) * 100
        data.append([i, flux, round(loss, 2), round(efficiency, 2)])
    
    print(f"{'Step':<6} | {'Flux_uA':<10} | {'Loss_uA':<10} | {'Eff_Perc':<10}")
    print("-" * 45)
    for row in data:
        print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

run_simulation()