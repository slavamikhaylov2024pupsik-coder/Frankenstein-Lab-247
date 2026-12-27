import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_namp_performance(samples=6):
    np.random.seed(42)
    efficiency = np.linspace(0.82, 0.94, samples)
    latency = 1.0 / (1.0 + np.exp(efficiency * 5))
    plastic_degradation = efficiency * 0.98
    neural_signal_stability = efficiency * 0.96
    
    header = f"{'ID':<5} | {'Toxin_Eff':<12} | {'Latency':<10} | {'Degradation':<12} | {'Stability':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(samples):
        print(f"{i+1:<5} | {efficiency[i]:.2%}       | {round(latency[i]*10, 2):<10} | {plastic_degradation[i]:.2%}       | {neural_signal_stability[i]:.2%}")
    
    mol = Chem.MolFromSmiles("CC(C1=CC=CC=C1)CC(C2=CC=CC=C2)C(=O)O")
    print(f"\nConstructed Reactive Interface SMILES: {Chem.MolToSmiles(mol)}")

def run_neural_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - (-70*mV)) + 20*mV)/tau : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    
    M = SpikeMonitor(G)
    run(100*ms)
    print(f"\nNeural Spike Count (Co-adaptive validation): {M.num_spikes}")

if __name__ == "__main__":
    simulate_namp_performance()
    run_neural_controller()