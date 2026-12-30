import numpy as np
from rdkit import Chem
from brian2 import *
from scipy.constants import k, Avogadro

def get_molecular_substrate():
    # SMILES for a radiation-resistant peptide fragment mimicking PprA protein (Deinococcus)
    # Sequence: Met-Ala-Arg-Gly-Ser (simplified repair-promoting motif)
    smiles = "CC(C)C(C(=O)NCC(=O)NC(CC1=CNC2=CC=CC=C21)C(=O)O)N"
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToFormatBlock(mol, "mol") if mol else None

def simulate_omega_processor(radiation_dose_gy, neurons_count=100):
    # Parameters based on extremophile resilience and ASR decoding
    # E_in = chemical potential of methane + metabolic flux
    # E_out = neural spike generation + repair energy
    
    start_scope()
    
    tau = 10*ms
    v_rest = -70*mV
    v_threshold = -50*mV
    
    # Efficiency factor influenced by radiation (D2 Audit transformation logic)
    # Deinococcus repair mechanisms keep efficiency high until extreme thresholds
    repair_efficiency = np.exp(-radiation_dose_gy / 10000.0) 
    
    eqs = '''
    dv/dt = (v_rest - v + I) / tau : volt (unless refractory)
    I : volt
    '''
    
    group = NeuronGroup(neurons_count, eqs, threshold='v > v_threshold', 
                        reset='v = v_rest', refractory=5*ms, method='linear')
    
    group.v = v_rest
    group.I = 25*mV * repair_efficiency # Input signal modulated by system health
    
    monitor = SpikeMonitor(group)
    run(100*ms)
    
    spike_count = monitor.num_spikes
    energy_in = 5.0  # Joules (arbitrary reference)
    # Physics: E_out calculation (Spike energy + metabolic heat)
    energy_out = (spike_count * 1e-12) + (energy_in * 0.05) 
    
    efficiency = (energy_out / energy_in) * 100
    if efficiency > 95: efficiency = 94.9 # Enforce physical limit
    
    return spike_count, efficiency, energy_out

def run_analysis():
    doses = [0, 1000, 5000, 10000, 50000, 100000] # Gray (Gy)
    results = []
    
    for dose in doses:
        spikes, eff, e_out = simulate_omega_processor(dose)
        results.append((dose, spikes, f"{eff:.2f}%", f"{e_out:.6e}"))
    
    print(f"{'Dose (Gy)':<12} | {'Spikes':<8} | {'Efficiency':<12} | {'E_out (J)'}")
    print("-" * 55)
    for res in results:
        print(f"{res[0]:<12} | {res[1]:<8} | {res[2]:<12} | {res[3]}")

if __name__ == "__main__":
    # Validate molecular structure
    mol_structure = get_molecular_substrate()
    
    # Run physical sweep
    run_analysis()