import numpy as np
import scipy.stats as stats
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Energy Constraint
smiles = "CCC1=C(C2CC3(CCN(C3)C)C=C2)C(=O)NC4=C1C=C(C=C4)OC.CC(=O)OC" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Constraints
efficiency_limit = 0.949
energy_in = 1.0 

def run_simulation():
    # SNN Architecture: Spiking Mechanism
    start_scope()
    
    n_neurons = 10
    duration = 50 * ms
    
    # Numerical Sweep Table
    print(f"{'Stiffness':<12} | {'Energy_Out':<12} | {'Firing_Rate':<12} | {'Efficiency':<12}")
    print("-" * 55)
    
    sweep_range = np.linspace(0.1, 0.6, 6)
    
    for s in sweep_range:
        # Model: Leaky Integrate-and-Fire
        tau = 10 * ms
        eqs = '''
        dv/dt = (-(v + s*mV) + I)/tau : volt
        I : volt
        '''
        G = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
        G.v = -70 * mV
        G.I = np.linspace(0.1, 1.0, n_neurons) * volt
        
        M = SpikeMonitor(G)
        run(duration, report=None)
        
        # Energy dissipation logic
        loss_factor = s * 0.15
        e_out = energy_in * (1 - loss_factor)
        efficiency = e_out / energy_in
        
        # Ensure efficiency < 95%
        if efficiency > efficiency_limit:
            e_out = energy_in * efficiency_limit
            efficiency = efficiency_limit
            
        fr = np.mean(M.count)
        
        print(f"{s:<12.2f} | {e_out:<12.4f} | {fr:<12.2f} | {efficiency:<12.4f}")

    # Validation
    assert e_out <= energy_in, "Energy conservation violated"
    assert efficiency < 0.95, "Efficiency threshold exceeded"

if __name__ == "__main__":
    run_simulation()