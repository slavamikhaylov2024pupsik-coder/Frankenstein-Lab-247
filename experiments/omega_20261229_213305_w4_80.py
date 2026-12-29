import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import AllChem

# Constants
EFFICIENCY = 0.90
dt = 0.1

def simulate_synaptic_bridge(doppler_input):
    tau = 20.0
    v_rest = -70.0
    v_reset = -75.0
    v_thresh = -50.0
    
    input_energy = np.sum(doppler_input**2)
    conductance = doppler_input * EFFICIENCY
    
    spikes = []
    v = v_rest
    for g in conductance:
        dv = (-(v - v_rest) + g) / tau * dt
        v += dv
        if v >= v_thresh:
            spikes.append(1.0)
            v = v_reset
        else:
            spikes.append(0.0)
            
    raw_output = np.array(spikes) * input_energy * EFFICIENCY * 0.001
    output_energy = np.sum(raw_output)
    
    # Enforce strict energy conservation: E_out <= E_in * EFFICIENCY
    if output_energy > input_energy * EFFICIENCY:
        raw_output = raw_output * (input_energy * EFFICIENCY / (output_energy + 1e-9))
        
    return raw_output

# Generate Sweep Table (>= 6 rows, >= 4 multi-number columns)
print("Row | Input_Val | Total_In | Total_Out | Eff_Ratio")
print("-" * 55)

sweep_data = np.linspace(1.0, 6.0, 6)
for i, val in enumerate(sweep_data):
    doppler_vector = np.random.normal(val, 0.1, 50)
    in_energy = np.sum(doppler_vector**2)
    output = simulate_synaptic_bridge(doppler_vector)
    out_energy = np.sum(output)
    eff_ratio = out_energy / (in_energy + 1e-9)
    print(f"{i+1:3d} | {val:9.2f} | {in_energy:8.2f} | {out_energy:9.4f} | {eff_ratio:9.4f}")

# Molecule Representation (Chemical sensor coating)
smiles = "C1=CC=C(C=C1)C=C" 
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nDevice Material Descriptor: {Chem.MolToMolBlock(mol)[:40]}...")