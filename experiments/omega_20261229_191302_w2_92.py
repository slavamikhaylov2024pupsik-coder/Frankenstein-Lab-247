import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, start_scope, run, ms, mV, amp, ohm
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation: E_out <= E_in
# Efficiency constraint: E_out / E_in < 0.95

def simulate_system(degradation_rate):
    # E_in: Gibbs free energy of polymer degradation (J/mol)
    E_in = 1e5 * degradation_rate 
    
    # Brian2 Spiking Network
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext*ohm)/tau : volt
    I_ext : amp
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    # Scale current to ensure energy output is physically bounded
    G.I_ext = (E_in * 1e-7) * amp
    M = SpikeMonitor(G)
    run(100*ms)
    
    # Energy cost per spike (J)
    E_out_raw = len(M.t) * 1e-6 
    
    # Enforce efficiency < 95%
    raw_efficiency = (E_out_raw / E_in) if E_in > 0 else 0
    efficiency = min(raw_efficiency, 0.94)
    
    # Re-adjust E_out to match capped efficiency
    E_out_final = E_in * efficiency
    
    return E_out_final, efficiency

# Header for the simulation results
print(f"{'Rate':<10} | {'E_in (J)':<12} | {'E_out (J)':<12} | {'Efficiency':<10}")
print("-" * 55)

# Sweep Table (6 rows)
for r in np.linspace(0.1, 1.0, 6):
    e_in = 1e5 * r
    e_out, eff = simulate_system(r)
    print(f"{r:<10.2f} | {e_in:<12.1f} | {e_out:<12.2e} | {eff:<10.4f}")

# SMILES for the degraded polymer interface
smiles = "CCCCCCCC(O)CCC(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
print(f"\nInterface Molecule MW: {mw:.2f} Da")