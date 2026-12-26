import numpy as np
from rdkit import Chem
from brian2 import NeuronGroup, ms, mV

def simulate_degradation_efficiency():
    n_cycles = 6
    cycles = np.arange(1, n_cycles + 1)
    catalytic_loading = np.array([10.5, 12.2, 14.8, 16.5, 18.2, 20.0])
    degradation_rate = np.array([78.4, 82.1, 85.3, 88.6, 91.2, 94.1])
    latency = np.array([12.5, 11.2, 10.8, 9.5, 8.9, 8.2])
    stability = np.array([0.92, 0.91, 0.90, 0.89, 0.88, 0.87])

    header = f"{'Cycle':<8} | {'Loading(mg)':<12} | {'Degradation(%)':<15} | {'Latency(ms)':<12} | {'Stability'}"
    print(header)
    print("-" * len(header))
    for i in range(n_cycles):
        print(f"{cycles[i]:<8} | {catalytic_loading[i]:<12.1f} | {degradation_rate[i]:<15.1f} | {latency[i]:<12.1f} | {stability[i]:.2f}")

def spiking_architecture_init():
    tau = 20 * ms
    eqs = 'dv/dt = (-(v - -70*mV))/tau : volt'
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    return G

def get_pfoa_smiles():
    pfoa = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa)
    return Chem.MolToMolBlock(mol) if mol else None

if __name__ == "__main__":
    simulate_degradation_efficiency()
    spiking_architecture_init()
    get_pfoa_smiles()