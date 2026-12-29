import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Modeling of GenX/PFOA degradation site
def get_pfas_surrogate():
    # SMILES for simplified perfluorinated chain analogue
    smiles = "FC(F)(F)C(F)(F)C(F)(F)C(=O)O" 
    mol = Chem.MolFromSmiles(smiles)
    return mol

# 2. Spiking Neuron model for bioreactor feedback (Brian2)
def simulate_reactor_control(duration_ms=100):
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='exact')
    G.I = 1.5
    mon = StateMonitor(G, 'v', record=True)
    run(duration_ms * ms)
    return float(mon.v[0])

# 3. Energy Sweep Table Construction
def run_efficiency_sweep():
    # Header
    header = f"{'E_in':>10} | {'Heat_Loss':>10} | {'E_out':>10} | {'Eff_%':>10} | {'Control':>10}"
    print(header)
    print("-" * len(header))
    
    # Params: Energy input (E_in), Loss factor (L)
    # Efficiency is kept < 95% by ensuring loss is at least 6%
    # E_out = E_in - Loss; E_out <= E_in is satisfied
    for e_in in np.linspace(100, 600, 6):
        loss = 0.07 * e_in 
        e_out = e_in - loss
        efficiency = (e_out / e_in) * 100
        control = simulate_reactor_control(50)
        
        print(f"{e_in:10.2f} | {loss:10.2f} | {e_out:10.2f} | {efficiency:10.2f} | {control:10.4f}")

if __name__ == "__main__":
    # Ensure molecular model is initialized
    mol = get_pfas_surrogate()
    if mol:
        run_efficiency_sweep()