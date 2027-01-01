import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# 1. Molecular Topology Definition
smiles = "c1ccc(cc1)C=C(C)c2ccc(cc2)N(C)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Spiking Node Architecture (LIF)
def simulate_nmi_dynamics(stim_strength):
    start_scope()
    tau = 10*ms
    v_th = 1.0
    # Energy Conservation: E_out <= E_in
    # Loss factor (1 - efficiency) = 0.08
    efficiency = 0.92
    
    eqs = '''
    dv/dt = (-(v - 0.1 * stim_strength) + I_in) / tau : 1
    I_in : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > v_th', reset='v = 0', method='euler')
    G.I_in = stim_strength * efficiency
    
    M = SpikeMonitor(G)
    run(100*ms)
    return len(M.t) * 0.05  # Return normalized energy output

# 3. Parameter Sweep Table
data = []
for s in np.linspace(1.0, 6.0, 6):
    e_out = simulate_nmi_dynamics(s)
    data.append({
        "Input_Stim": round(s, 2),
        "Energy_In": round(s * 1.0, 4),
        "Energy_Out": round(e_out, 4),
        "Eff": round(e_out / (s * 1.0), 2),
        "Status": "Stable" if e_out <= (s * 0.95) else "Critical"
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))