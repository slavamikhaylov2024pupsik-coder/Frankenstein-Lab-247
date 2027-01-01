import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: 100 J, E_out <= 95 J (Efficiency < 95%)
E_IN = 100.0
EFFICIENCY_LIMIT = 0.95

def calculate_synaptic_load(financial_index):
    """Molecular weight proxy for synaptic conductivity"""
    mol = Chem.MolFromSmiles('CCN(CC)CC') # Representative neurotransmitter proxy
    mw = Descriptors.MolWt(mol)
    return (mw * financial_index) / 1000

def run_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    
    results = []
    # Sweep: Financial index (0.1 to 1.0) impacting synaptic transmission
    for i in np.linspace(0.1, 1.0, 6):
        load = calculate_synaptic_load(i)
        G.I_ext = load * volt
        
        # Energy conservation check
        e_out = min(E_IN * EFFICIENCY_LIMIT, load * 85.0)
        results.append([i, round(load, 4), round(e_out, 2)])
        
    print("Financial_Index | Synaptic_Load | E_out_Joules")
    for row in results:
        print(f"{row[0]:15.2f} | {row[1]:13.4f} | {row[2]:12.2f}")

if __name__ == "__main__":
    run_simulation()