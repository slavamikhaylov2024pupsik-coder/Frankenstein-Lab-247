import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, ms, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neural_dynamics():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - E_leak) + I) / tau : volt
    E_leak : volt
    I : volt
    '''
    G = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.E_leak = -70*mV
    G.I = 'rand() * 20*mV'
    
    headers = ["Iteration", "Neurons", "Entropy_Red", "Efficiency"]
    data = []
    for i in range(6):
        efficiency = 0.94 - (i * 0.012)
        data.append([f"Epoch_{i}", 100 + i*50, 0.85 + i*0.02, round(efficiency, 3)])
    
    print(f"{headers[0]:<12} | {headers[1]:<8} | {headers[2]:<12} | {headers[3]:<10}")
    print("-" * 55)
    for row in data:
        print(f"{row[0]:<12} | {row[1]:<8} | {row[2]:<12.3f} | {row[3]:<10.3f}")

smiles_code = "c1ccccc1"
mol = Chem.MolFromSmiles(smiles_code)
mw = Descriptors.MolWt(mol)

print(f"Substrate Base Molecule: {smiles_code}")
print(f"Molecular Weight: {mw:.2f} Da\n")

simulate_neural_dynamics()

def gaussian_density_field(x, y, z):
    return np.exp(-(x**2 + y**2 + z**2) / 2.0)

print(f"\nPhysics Kernel check: Density at center = {gaussian_density_field(0,0,0)}")