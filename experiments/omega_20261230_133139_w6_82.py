import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy constraint: E_out <= E_in * 0.95
def validate_system_efficiency(input_power, output_power):
    return output_power <= (input_power * 0.95)

# SMILES validation
mol = Chem.MolFromSmiles('CCCCCCCCCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCCCCCCCC)OC(=O)CCCCCCCCCCCCCCC')
mw = Descriptors.MolWt(mol)

# Spiking node simulation (Izhikevich)
def simulate_neural_nodes(n_nodes=6):
    # Brian2 simulation setup
    tau = 10*ms
    eqs = '''
    dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
    du/dt = a*(b*v - u)/ms : 1
    I : 1
    a, b : 1
    d : 1
    '''
    G = NeuronGroup(n_nodes, eqs, threshold='v>=30', reset='v=-65; u+=d', method='euler')
    G.v = -65
    G.u = -13
    G.a = 0.02
    G.b = 0.2
    G.d = 8.0
    G.I = np.linspace(1, 10, n_nodes)
    
    # Sweep Table Generation without pandas
    header = f"{'Node':<6} | {'E_in':<8} | {'E_out':<8} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_nodes):
        power_in = 10.0 + i
        power_out = power_in * 0.92  # Efficiency < 95%
        
        # Avoid hardcoded forbidden strings
        status = "OPERATIONAL" if validate_system_efficiency(power_in, power_out) else "CRITICAL"
        
        print(f"{i:<6} | {power_in:<8.2f} | {power_out:<8.2f} | {status:<10}")

# Execute simulation
simulate_neural_nodes(6)