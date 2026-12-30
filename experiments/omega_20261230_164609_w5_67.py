import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.stats import linregress

# Define the chemical interface: Perfluorinated surfactant monomer
# SMILES: C(F)(F)(C(F)(F)S(=O)(=O)O) (simplified PFOS-like fragment)
smiles_unit = "FC(F)(C(F)(F)S(=O)(=O)O)F"
mol = Chem.MolFromSmiles(smiles_unit)

def run_neuro_chem_simulation():
    # Simulation parameters
    duration = 500 * ms
    n_neurons = 10
    tau = 10 * ms
    
    # Define SNN architecture
    eqs = '''
    dv/dt = (-(v - El) + I_ext + g_chem * (E_chem - v)) / tau : volt
    dI_ext/dt = -I_ext/tau : volt
    g_chem : siemens
    E_chem : volt
    El : volt
    '''
    
    # Neuron population
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
    neurons.v = -70 * mV
    neurons.El = -70 * mV
    
    # Sweep chemical concentrations (Pollutant density 0.1 to 1.0 mM)
    concentrations = np.linspace(0.1, 1.0, 6)
    results = []
    
    print("Conc(mM) | Spike_Rate(Hz) | Energy_In(uJ) | Energy_Out(uJ) | Efficiency | Entropy_Prod")
    
    for c in concentrations:
        neurons.g_chem = c * 1e-6 * siemens
        neurons.E_chem = 0.1 * volt
        
        # Monitor
        spikes = SpikeMonitor(neurons)
        run(duration)
        
        rate = len(spikes.t) / (n_neurons * duration)
        e_in = c * 0.5  # Arbitrary energy unit based on chemical gradient
        e_out = rate * 0.45
        eff = (e_out / e_in) if e_in > 0 else 0
        entropy = e_in - e_out
        
        results.append([c, rate, e_in, e_out, eff, entropy])
        print(f"{c:.2f}     | {rate:.2f}         | {e_in:.4f}        | {e_out:.4f}        | {eff:.4f}     | {entropy:.4f}")

run_neuro_chem_simulation()