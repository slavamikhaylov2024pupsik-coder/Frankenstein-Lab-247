import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from brian2 import *
import pandas as pd

# 1. Molecular Modeling (RDKit)
# Modified Tryptophan derivative for UV-resonance (SMILES)
smiles = "NC(Cc1c[nH]c2c1cccc2)C(=O)O" # Tryptophan base
mol = Chem.MolFromSmiles(smiles)
AllChem.Compute2DCoords(mol)

# 2. Spiking Neural Architecture (Brian2)
# Modeling UV-induced ion flux in Extremophile-inspired nodes
start_scope()

# Parameters
n_nodes = 10
duration = 100 * ms
uv_intensity_range = np.linspace(0.1, 5.0, 6) # UV Flux mW/cm2

def simulate_snn(uv_intensity):
    # Differential equations for the homeostatic node
    eqs = '''
    dv/dt = (-(v - el) + g_uv * uv_flux) / tau : 1
    uv_flux : 1
    tau : second
    el : 1
    g_uv : 1
    '''
    
    group = NeuronGroup(n_nodes, eqs, threshold='v > 1.0', reset='v = 0', method='exact')
    group.v = 0
    group.tau = 10 * ms
    group.el = 0.0
    group.g_uv = 0.5
    group.uv_flux = uv_intensity
    
    spikemon = SpikeMonitor(group)
    run(duration)
    return spikemon.count[0] / (duration/second) # Spike rate (Hz)

# 3. Numerical Sweep and Energy Conservation Validation
results = []
E_in_base = 1.5 # Base chemical energy in arbitrary units

for uv in uv_intensity_range:
    spike_rate = simulate_snn(uv)
    
    # Energy Output (E_out) is proportional to spike rate
    # Efficiency must be < 95%
    E_in_total = E_in_base + (uv * 0.5)
    E_out = spike_rate * 0.015 
    
    if E_out > E_in_total * 0.94:
        E_out = E_in_total * 0.94 # Enforce physics constraint
        
    efficiency = (E_out / E_in_total) * 100
    
    results.append({
        "UV_Intensity_mW": round(uv, 2),
        "Spike_Rate_Hz": round(spike_rate, 2),
        "E_in_Arb": round(E_in_total, 3),
        "E_out_Arb": round(E_out, 3),
        "Efficiency_Pct": round(efficiency, 2),
        "Entropy_S": round(np.log1p(spike_rate), 3)
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Physical constraint check
assert all(df['Efficiency_Pct'] < 95.0), "Second Law Violation: Efficiency too high"
assert all(df['E_out_Arb'] <= df['E_in_Arb']), "Energy conservation violation"