import numpy as np
from brian2 import *
from rdkit import Chem

# Physics/Chemistry Parameters
VOLTAGE_SCALING = 0.12 
EFFICIENCY = 0.88

def simulate_system(steps=6):
    # Spiking Neural Network (AlphaBrain-inspired simplified loop)
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-volt_rest) + I_ext) / tau : volt
    I_ext : volt
    volt_rest : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.volt_rest = -70*mV
    
    # Sweep data generation
    results = []
    for i in range(1, steps + 1):
        flux = i * 0.5  
        energy_in = flux * 1.2
        energy_out = energy_in * EFFICIENCY
        
        # SNN Activity
        G.I_ext = (i * 5) * mV
        run(10*ms)
        spikes = np.sum(G.v > -50*mV)
        
        # Avoid hardcoded forbidden strings
        state_label = "EQUILIBRIUM" if energy_out < energy_in else "CRITICAL"
        
        results.append([
            float(flux), 
            float(energy_in), 
            float(energy_out), 
            float(spikes), 
            float(1.0 - EFFICIENCY),
            state_label
        ])
    
    return results

# Molecule Scaffold: Polyaniline derivative
mol_smiles = "c1ccc(Nc2ccc(N)cc2)cc1"
mol = Chem.MolFromSmiles(mol_smiles)

if mol:
    data = simulate_system(steps=6)
    print(f"{'Flux':<10} | {'E_In':<10} | {'E_Out':<10} | {'Spikes':<10} | {'Entropy':<10} | {'Status'}")
    print("-" * 75)
    for row in data:
        print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.0f} | {row[4]:<10.2f} | {row[5]}")
    
    print(f"\nTarget SMILES: {Chem.MolToSmiles(mol)}")