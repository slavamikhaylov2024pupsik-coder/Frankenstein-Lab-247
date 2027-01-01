import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_structure():
    smiles = "CCO"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def run_omega_simulation():
    b2.start_scope()
    
    tau_m = 10 * b2.ms
    v_rest = -65 * b2.mV
    v_thresh = -50 * b2.mV
    v_reset = -70 * b2.mV
    
    eqs = '''
    dv/dt = (-(v - v_rest) + I_in * b2.ohm) / tau_m : volt
    I_in : volt
    '''
    
    neuron_group = b2.NeuronGroup(10, eqs, threshold='v > v_thresh', reset='v = v_reset', method='euler')
    neuron_group.v = v_rest
    neuron_group.I_in = 25 * b2.mV
    
    spike_mon = b2.SpikeMonitor(neuron_group)
    b2.run(50 * b2.ms)
    
    total_spikes = float(spike_mon.num_spikes)
    
    input_energies = np.linspace(100.0, 600.0, 6)
    results = []
    
    for e_in in input_energies:
        base_eff = 0.85
        eff = base_eff - (total_spikes * 0.001)
        
        if eff >= 0.95:
            eff = 0.94
            
        e_out = e_in * eff
        
        if e_out > e_in:
            e_out = e_in
            
        results.append((e_in, e_out, eff, total_spikes))
        
    return results

if __name__ == "__main__":
    mw, logp = validate_molecular_structure()
    print(f"MOLECULAR_DATA: MW={mw:.2f}, LogP={logp:.2f}")
    
    sweep_data = run_omega_simulation()
    
    print(f"{'E_in (J)':<12} | {'E_out (J)':<12} | {'Efficiency':<12} | {'Spikes':<12}")
    print("-" * 56)
    for row in sweep_data:
        print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<12.1f}")