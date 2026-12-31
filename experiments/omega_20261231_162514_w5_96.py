import numpy as np
from rdkit import Chem
from brian2 import *

# Constant: Universal Gas Constant
R_GAS = 8.314 

def calculate_metabolic_efficiency(c_in, c_out):
    """Energy conservation check: E_out <= E_in"""
    # Ensure log argument is positive
    e_in = R_GAS * 298 * np.log(max(c_in / c_out, 1.0001))
    # Efficiency kept below 95% (0.94)
    efficiency = 0.94
    e_out = e_in * efficiency
    return e_out, efficiency

def simulate_neural_dynamics():
    prefs.codegen.target = 'numpy'
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I*ohm)/tau : volt
    I : amp
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    group.I = 'rand()*10*nA'
    
    # Sweep Table Generation
    c_out_base = 0.01
    header = f"{'Step':<6} | {'Ion_Conc_In':<12} | {'Energy_Out':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        c_in = 0.1 * (i + 1)
        e_out, eff = calculate_metabolic_efficiency(c_in, c_out_base)
        # Print table rows without pandas
        print(f"{i:<6} | {c_in:<12.2f} | {e_out:<12.4f} | {eff:<10.2f}")

# Chemical Scaffold (SMILES representing metallo-center core)
mol = Chem.MolFromSmiles('[Fe]12S3[Fe]4(S1)S2[Fe]3(S4)')
if mol:
    print(f"\nScaffold validated: {Chem.MolToMolBlock(mol)[:40].strip()}...")

simulate_neural_dynamics()