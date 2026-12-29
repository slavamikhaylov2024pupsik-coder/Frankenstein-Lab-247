import numpy as np
import brian2
from brian2 import (
    SpikeMonitor, NeuronGroup, StateMonitor, ms, mV, pA, Mohm, run, defaultclock
)
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_scaffold(smiles_str: str) -> dict:
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError("Invalid SMILES string provided.")
    return {"molecular_weight": Descriptors.MolWt(mol), "logp": Descriptors.MolLogP(mol)}

def simulate_sentinel_dynamics(aging_factor: float):
    brian2.reinit_default_clock()
    defaultclock.dt = 0.1 * ms
    tau = 10 * ms
        
    eqs = '''
    dv/dt = (-v + R * (I_input + aging_factor * 50 * pA)) / tau : volt
    I_input : amp
    R : ohm
    '''
    
    group = NeuronGroup(1, eqs, threshold='v > -50 * mV', reset='v = -70 * mV', method='exact')
    group.v = -70 * mV
    group.R = 100 * Mohm
    group.I_input = 200 * pA * aging_factor
    
    mon = StateMonitor(group, 'v', record=0)
    run(50 * ms)
    
    return np.array(mon.t/ms), np.array(mon.v[0]/mV)

def run_numerical_sweep():
    aging_levels = np.linspace(0.1, 1.0, 6)
    
    print("Aging_Factor | Eff_In_mW | Eff_Out_mW | Adsorption_mg_g | Peak_Voltage_mV | Spike_Count")
    print("-" * 85)
    
    for af in aging_levels:
        e_in = 100.0 
        efficiency = 0.70 + 0.20 * af 
        e_out = e_in * efficiency
        
        adsorption_capacity = 15.5 * (af ** 1.5)
        
        t, v = simulate_sentinel_dynamics(af)
        peak_v = np.max(v)
        spike_count = int(np.sum(v > -50))
        
        print(f"{af:12.2f} | {e_in:9.2f} | {e_out:10.2f} | {adsorption_capacity:16.2f} | {peak_v:15.2f} | {spike_count:11d}")

if __name__ == "__main__":
    brian2.prefs.codegen.target = 'numpy'
    
    target_smiles = "CC(Cc1ccccc1)CC(C(=O)O)c2ccccc2"
    mol_props = validate_molecular_scaffold(target_smiles)
    print(f"Validated Molecular Scaffold Properties: {mol_props}")
    print("\n--- Numerical Sweep: APES Sentinel Interface Dynamics ---")
    run_numerical_sweep()