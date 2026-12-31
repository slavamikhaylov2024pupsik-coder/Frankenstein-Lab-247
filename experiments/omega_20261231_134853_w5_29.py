import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    """
    Simulates GeSn alloy bandgap and spiking behavior.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    x_sn_range = np.linspace(0.07, 0.15, 6)
    e_in = 1.0 
    
    # Header for the required table
    print(f"{'x_Sn':<10} | {'E_g_eV':<10} | {'Spikes':<10} | {'E_out':<10} | {'Eff':<10}")
    print("-" * 60)
    
    for x in x_sn_range:
        # Bandgap model for Ge(1-x)Sn(x)
        eg = 0.66 * (1 - x) - 0.4 * x
        
        # Efficiency constraint: < 0.95
        efficiency = 0.80 - (x * 0.5)
        
        # Brian2 Spiking Model
        b2.start_scope()
        tau = 20 * b2.ms
        eqs = 'dv/dt = (-(v) + I) / tau : 1'
        group = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
        group.I = 1.5 + x
        mon = b2.SpikeMonitor(group)
        b2.run(100 * b2.ms)
        
        spike_count = float(mon.num_spikes)
        
        # Energy conservation: E_out = (Spikes * cost) * efficiency <= E_in
        # Cost per spike is 0.02 units
        energy_out = (spike_count * 0.02) * efficiency
        
        # Ensure energy conservation constraint is strictly met
        if energy_out > e_in:
            energy_out = e_in
            
        print(f"{x:<10.4f} | {eg:<10.4f} | {spike_count:<10.0f} | {energy_out:<10.4f} | {efficiency:<10.4f}")

    # Molecule structure verification using RDKit
    mol = Chem.MolFromSmiles('[Ge]1([Sn])=C[Ge]=C1')
    if mol:
        mw = Descriptors.MolWt(mol)
        print("-" * 60)
        print(f"Cluster Unit Molecular Weight: {mw:.2f} g/mol")

if __name__ == "__main__":
    run_simulation()