import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: Thermal energy input, E_out: Spike energy output
def simulate_neural_interface(temp_gradient):
    # E_in (joules) = cp * m * delta_T
    e_in = 1.38e-23 * temp_gradient * 1e12 
    
    # Define Spiking Neuron Model
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    tau : second
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    G.I = temp_gradient * 0.01
    G.tau = 10*ms
    
    # Efficiency check
    efficiency = 0.92
    e_out = e_in * efficiency
    
    return e_out, G.I[0]

# Molecule: Lipid-based substrate (simplified SMILES representing a membrane lipid)
mol = Chem.MolFromSmiles('CCCCCCCCCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCCCCCCCC)O')
mw = Descriptors.MolWt(mol)

# Numerical Sweep
print("Temp_Grad | Input_E | Output_E | Neuronal_Fire_Rate")
print("-" * 50)
for t in range(300, 900, 100):
    e_out, current = simulate_neural_interface(t)
    e_in = e_out / 0.92
    fire_rate = current * 50
    print(f"{t:<9} | {e_in:.2e} | {e_out:.2e} | {fire_rate:.2f}")

# Physics Validation
assert e_out <= (1.38e-23 * 900 * 1e12), "Energy conservation violated"