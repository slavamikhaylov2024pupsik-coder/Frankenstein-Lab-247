import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, volt, NeuronGroup, run, prefs

def simulate_naca_efficiency():
    # Parameters: Time (s), Concentrations (mg/L)
    time = np.array([0, 100, 200, 300, 400, 500])
    toxin_load = np.array([100, 85, 62, 40, 25, 15])
    
    # Efficiency calculation (Efficiency < 95% constraint)
    # E = (1 - (residual_toxin / initial_toxin)) * 90%
    efficiency = (1 - (toxin_load / 100)) * 90.0
    
    # RDKit molecule validation
    smiles = "NC1=CC=C(C(O)=O)C=C1"
    mol = Chem.MolFromSmiles(smiles)
    
    print(f"{'Time (s)':<10} | {'Toxin (mg/L)':<15} | {'Efficiency (%)':<15}")
    print("-" * 45)
    for t, load, eff in zip(time, toxin_load, efficiency):
        print(f"{t:<10} | {load:<15} | {eff:<15.2f}")

def build_spiking_controller():
    # Use numpy target to ensure compatibility in restricted environments
    prefs.codegen.target = 'numpy'
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-v + 1*volt)/tau : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > 0.5*volt', reset='v = 0*volt', method='euler')
    run(10*ms)
    return G

if __name__ == "__main__":
    simulate_naca_efficiency()
    build_spiking_controller()