import numpy as np
import brian2
from rdkit import Chem
import scipy.constants as const

def run_simulation():
    # Initialize Brian2 environment
    brian2.prefs.codegen.target = 'numpy'
    brian2.defaultclock.dt = 0.1 * brian2.ms
    
    # Define neural dynamics
    tau = 10 * brian2.ms
    eqs = 'dv/dt = (-(v + 65*brian2.mV) + 10*brian2.mV) / tau : volt'
    G = brian2.NeuronGroup(10, eqs, threshold='v > -50*brian2.mV', 
                           reset='v = -70*brian2.mV', method='euler')
    brian2.run(10 * brian2.ms)

    # Chemical structure validation
    mol = Chem.MolFromSmiles('O=[Si](=O)O[Al](O)O')
    
    # Table Header
    print(f"{'V_thresh':<10} | {'E_in':<8} | {'E_out':<8} | {'Eff':<8} | {'Phi':<8} | {'State'}")
    print("-" * 65)
    
    # Simulation loop for 6 rows
    for i in range(6):
        v_thresh = -50 + i
        e_in = 1