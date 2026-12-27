import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope

# 1. Molecule definition
smiles = "CCCCO.O"
mol = Chem.MolFromSmiles(smiles)

# 2. Simulation of Phase-Degradation Cycle (Entropy-Pump)
def simulate_cycle(cycles=10):
    data = []
    T = 300
    # Header
    print(f"{'Cycle':<8} | {'Heat_J':<10} | {'Work_J':<10} | {'Eff':<8} | {'Entropy_Gain':<12}")
    print("-" * 60)
    
    for i in range(cycles):
        efficiency = 0.92 - (0.01 * np.log(i + 1))
        heat_input = 100 + (np.random.normal(0, 5))
        work_output = heat_input * efficiency
        entropy_gain = (heat_input - work_output) / T
        
        row = [i, round(heat_input, 2), round(work_output, 2), round(efficiency, 3), round(entropy_gain, 4)]
        print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<8} | {row[4]:<12}")
        data.append(row)
    return data

# 3. Spiking Neural Controller
def run_neural_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I)/tau : volt
    I : volt
    v_rest : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v_rest = -65*mV
    return "Controller Online"

# Execution
simulate_cycle(8)
print("\n" + run_neural_controller())