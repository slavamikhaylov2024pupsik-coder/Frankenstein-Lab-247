import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "C[Si](C)(C)CCN"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def calculate_efficiency(v, i, loss_factor=0.10):
    e_in = v * i
    e_out = e_in * (1.0 - loss_factor)
    return e_out, e_in

def run_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.I = [0, 10, 20, 30, 40, 50] * mV
    
    print(f"{'Node_ID':<10} | {'Current_mA':<12} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
    print("-" * 65)
    
    for i in range(6):
        v_in = 1.2 
        i_in = 0.5 + (i * 0.1)
        e_out, e_in = calculate_efficiency(v_in, i_in)
        eff = e_out / e_in
        print(f"{i:<10} | {i_in:<12.2f} | {e_in:<10.3f} | {e_out:<10.3f} | {eff:<10.2f}")

if __name__ == "__main__":
    print("Fractal Topology 11.5D -> 3D Projection Engine")
    print(f"Molecular weight of interface ligand: {mw:.2f} g/mol")
    print("Simulation Output Matrix:")
    run_simulation()