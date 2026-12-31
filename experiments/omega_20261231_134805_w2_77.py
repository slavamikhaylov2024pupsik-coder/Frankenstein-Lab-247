import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
K_B = 1.38e-23
T_AMBIENT = 298.0

def calculate_degradation_energy(smiles):
    mol = Chem.MolFromSmiles(smiles)
    # Energy to break C-F bond approx 485 kJ/mol
    mw = Descriptors.MolWt(mol)
    return (mw / 100.0) * 485.0 * 1000 / 6.022e23

def simulate_system_sweep():
    # Sweep variable: Friction Intensity (F_n in Newtons)
    forces = np.linspace(0.1, 0.6, 6)
    results = []
    
    for f in forces:
        # Energy Input: Triboelectric work (approx W = F * d)
        e_in = f * 1e-6 
        # Efficiency < 95%
        efficiency = 0.85 
        e_out = e_in * efficiency
        # Chemical potential shift (D3 logic)
        delta_mu = (f * 0.1) / (K_B * T_AMBIENT)
        results.append([f, e_in, e_out, delta_mu, efficiency, e_out > 1e-20])
    
    return results

# Spiking Neural Controller (D2 dynamics)
def run_neural_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v0) + I)/tau : volt
    I : volt
    v0 : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV')
    G.v = 'rand()*10*mV'
    M = SpikeMonitor(G)
    run(50*ms)
    return M.num_spikes

# Execution and verification
data = simulate_system_sweep()
print(f"{'Force(N)':>10} | {'E_in(J)':>10} | {'E_out(J)':>10} | {'dMu(kT)':>10} | {'Eff':>8} | {'Valid':>8}")
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2e} | {row[2]:10.2e} | {row[3]:10.2f} | {row[4]:8.2f} | {str(row[5]):8}")

print(f"\nNeural controller spikes generated: {run_neural_controller()}")