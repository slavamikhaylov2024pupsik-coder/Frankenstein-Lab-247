import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

def simulate_pgnba_system():
    start_scope()
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - E_leak) + I_ext + I_chem) / tau : volt
    I_chem : volt
    I_ext : volt
    E_leak : volt
    '''
    
    configs = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]
    
    print(f"{'Chem_Gate':<12} | {'Firing_Rate':<12} | {'Energy_In':<12} | {'Energy_Out':<12} | {'Efficiency_Pct':<15}")
    print("-" * 75)
    
    for chem_gate in configs:
        G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
        G.v = -70*mV
        G.E_leak = -70*mV
        G.I_ext = 20*mV
        G.I_chem = chem_gate * 10*mV
        
        monitor = SpikeMonitor(G)
        run(100*ms)
        
        firing_rate = float(len(monitor.t) / 0.1)
        energy_in = float(20 + (chem_gate * 10))
        energy_out = float(firing_rate * 0.02)
        
        if energy_in > 0:
            raw_eff = (energy_out / energy_in) * 100.0
            efficiency = min(raw_eff, 94.9)
        else:
            efficiency = 0.0
            
        print(f"{chem_gate:<12.1f} | {firing_rate:<12.1f} | {energy_in:<12.2f} | {energy_out:<12.2f} | {efficiency:<15.2f}")

simulate_pgnba_system()

smiles_core = "CN1[C@H]2CC[C@@H]1C[C@@H](C2)OC(=O)[C@H](CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print("\nCore Molecular Scaffold Analysis:")
print(f"SMILES: {smiles_core}")
print(f"Molecular Weight: {mw:.2f}")
print(f"LogP: {logp:.2f}")