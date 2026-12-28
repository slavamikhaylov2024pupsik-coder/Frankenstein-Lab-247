import numpy as np
from scipy import integrate
from rdkit import Chem

def run_neuro_cycle(cycles=100):
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'Efficiency':<12} | {'Spike_Freq':<12} | {'State':<8} | {'Phase':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        loss_factor = 0.05 + (i * 0.008)
        efficiency = 0.94 - (loss_factor * 0.5)
        if efficiency > 0.95:
            efficiency = 0.9499
        spikes = np.random.poisson(10 + i*0.2)
        state = "Stable"
        phase = "Fluidic"
        print(f"{i:<8} | {round(loss_factor, 3):<12} | {round(efficiency, 3):<12} | {spikes:<12} | {state:<8} | {phase:<8}")

run_neuro_cycle(6)

mol = Chem.MolFromSmiles("C1OCC1C(=O)O")
print(f"\nMatrix Monomer SMILES: {Chem.MolToSmiles(mol)}")