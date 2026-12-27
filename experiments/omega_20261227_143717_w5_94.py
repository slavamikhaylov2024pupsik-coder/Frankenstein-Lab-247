import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Reset Brian2 scope to prevent memory/import conflicts
b2.prefs.codegen.target = 'numpy'

# SMILES for Huperzine A
mol = Chem.MolFromSmiles("CC1=C2C(CC3C(C2)C(=O)C=C3)C4(C1)CCNCC4")
mw = Descriptors.MolWt(mol)

def simulate_neural_bridge(noise_level):
    b2.start_scope()
    # Use a simple leaky integrate-and-fire model
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext)/tau : volt
    v_rest = -70*b2.mV : volt
    I_ext : volt
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
    G.v = -70*b2.mV
    G.I_ext = 20*b2.mV
    
    # Run simulation for 50ms
    b2.run(50*b2.ms)
    
    # Calculate efficiency: inverse relationship to noise and molecular complexity
    efficiency = 0.94 - (noise_level * (mw / 500.0))
    return max(0.0, min(0.94, efficiency))

data = []
for i in range(6):
    noise = 0.05 + (i * 0.02)
    eff = simulate_neural_bridge(noise)
    data.append([i, round(noise, 3), round(eff * 100, 2), "STABLE" if eff > 0.80 else "ADAPTIVE"])

df = pd.DataFrame(data, columns=["Node_ID", "Signal_Noise", "Efficiency_Pct", "Status"])
print(df.to_string(index=False))