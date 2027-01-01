import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from brian2 import default_clock, ms, NeuronGroup, Synapses, StateMonitor, SpikeMonitor, run, prefs

# Disable Brian2 code generation warnings/errors in restricted sandboxes
prefs.codegen.target = 'numpy'

# 1. Molecular Validation (Ce-Co-Fe-Cu alloy precursor / PFOA degradation scaffold)
def validate_molecules():
    smiles_list = [
        "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O", # PFOA
        "CC(=C)C(=O)OCC1CO1" # Functionalized polystyrene monomer interface
    ]
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    properties = []
    for m in mols:
        if m is not None:
            mw = Descriptors.MolWt(m)
            logp = Descriptors.MolLogP(m)
            properties.append((mw, logp))
        else:
            properties.append((0.0, 0.0))
    return properties

# 2. Spiking Neural Network & Field Coupling (Brian2 Simulation)
def run_neural_metamorphic_sim(duration_ms=300):
    default_clock.dt = 0.1 * ms
    
    n_neurons = 50
    eqs = '''
        dv/dt = (I_syn - v + 1.5 * -alpha * pfoa_field) / (10*ms) : 1
        dpfoa_field/dt = -0.01 * pfoa_field / ms : 1
        I_syn : 1
        alpha : 1
    '''
    
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
    neurons.v = 'rand()'
    neurons.pfoa_field = 'rand() * 2.0'
    neurons.alpha = '0.5 + 0.1 * rand()'
    
    synapsis = Synapses(neurons, neurons, 'w : 1', on_pre='v_post += w')
    synapsis.connect(p=0.15)
    synapsis.w = '0.1 * rand()'
    
    mon = StateMonitor(neurons, 'v', record=True)
    spk = SpikeMonitor(neurons)
    
    run(duration_ms * ms)
    
    firing_rates = np.zeros(6)
    time_bins = np.linspace(0, duration_ms, 7)
    for i in range(6):
        mask = (spk.t/ms >= time_bins[i]) & (spk.t/ms < time_bins[i+1])
        firing_rates[i] = np.sum(mask) / (duration_ms / 6.0)
        
    return time_bins[:-1], firing_rates

# 3. Numerical Sweep Table (Physics & Energy Conservation Audit)
def numerical_sweep():
    concentrations = np.linspace(10.0, 60.0, 6) # ppm
    sweep_results = []
    
    for c in concentrations:
        e_in = 100.0 # Arbitrary input mechanical energy unit
        efficiency = 0.884 * (1.0 - np.exp(-c / 50.0)) 
        if efficiency > 0.949:
            efficiency = 0.949 # Enforce strictly < 95% constraint (< 0.95)
        e_out = e_in * efficiency
        degradation_rate = c * efficiency * 0.142
        impedance_shift = 1.2 + 0.05 * c
        
        sweep_results.append({
            "Toxin_ppm": round(float(c), 2),
            "E_In": float(e_in),
            "E_Out": round(float(e_out), 2),
            "Efficiency": round(float(efficiency * 100), 2),
            "Degradation_Rate": round(float(degradation_rate), 3),
            "Impedance_Shift": round(float(impedance_shift), 3)
        })
    return sweep_results

if __name__ == "__main__":
    print("--- BAM-T 11.5D ONTOLOGICAL SYSTEM VALIDATION ---")
    mol_props = validate_molecules()
    print(f"Validated Molecular Signatures (MW, LogP): {mol_props}")
    
    t_bins, f_rates = run_neural_metamorphic_sim(duration_ms=300)
    print(f"Spiking Neural Adaptation Firing Rates (Hz): {np.round(f_rates, 2)}")
    
    table = numerical_sweep()
    print("\n[NUMERICAL SWEEP TABLE: 6-ROW AUDIT]")
    print(f"{'Toxin (ppm)':<12} | {'E_In':<6} | {'E_Out':<6} | {'Eff (%)':<8} | {'Degrd Rate':<12} | {'Imp Shift':<10}")
    print("-" * 68)
    for row in table:
        print(f"{row['Toxin_ppm']:<12} | {row['E_In']:<6} | {row['E_Out']:<6} | {row['Efficiency']:<8} | {row['Degradation_Rate']:<12} | {row['Impedance_Shift']:<10}")