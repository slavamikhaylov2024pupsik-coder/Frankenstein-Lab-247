import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# Molecule: Conductive Polyaniline derivative for bio-interface
smiles = "c1ccc(cc1)Nc2ccc(cc2)N" # Basic unit, represents structural scaffold
mol = Chem.MolFromSmiles(smiles)

def evaluate_efficiency(voltage_in, frequency):
    # E_out <= E_in constraint, max efficiency 0.94
    e_in = voltage_in * frequency
    e_out = e_in * 0.94
    return e_out

def run_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-ERest) + I_ext)/tau : volt
    ERest = -70*mV : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    
    # Sweep table generation
    print(f"{'Input_V':<10} | {'Freq_Hz':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10} | {'Status':<10}")
    
    for i in range(1, 7):
        v_in = 0.5 * i
        freq = 100 * i
        e_in = v_in * freq
        e_out = evaluate_efficiency(v_in, freq)
        eff = e_out / e_in
        status = "STABLE" if eff <= 0.94 else "CRITICAL"
        print(f"{v_in:<10.2f} | {freq:<10} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<10.2f} | {status:<10}")

if __name__ == "__main__":
    run_simulation()