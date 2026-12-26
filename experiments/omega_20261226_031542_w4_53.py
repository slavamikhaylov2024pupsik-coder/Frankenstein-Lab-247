import numpy as np
from scipy.constants import R, zero_Celsius
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_paec_node():
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    
    smiles_archeal_lipid = "CO[C@H](COP(=O)(O)O[C@H]3CO[C@H](O[C@H]3CO)CO)CO"
    mol = Chem.MolFromSmiles(smiles_archeal_lipid)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    porosity, tortuosity, temp_c, rh = 0.78, 1.45, 35.0, 0.45
    T_k = temp_c + zero_Celsius
    p_sat = 10.0 ** (8.07131 - (1730.63 / (233.426 + temp_c))) * 133.322
    p_actual = p_sat * rh
    ideal_flux = (porosity / tortuosity) * p_actual / np.sqrt(2 * np.pi * 0.018 * R * T_k)
    real_efficiency = 0.824
    actual_flux = ideal_flux * real_efficiency

    tau = 10 * b2.ms
    eqs = 'dv/dt = ((-v + 10*b2.mV) / tau) + (1.5*b2.mV*xi)/b2.sqrt(b2.ms) : volt'
    group = b2.NeuronGroup(100, eqs, threshold='v > 8*b2.mV', reset='v = 0*b2.mV', method='euler')
    mon = b2.SpikeMonitor(group)
    b2.run(50 * b2.ms)
    spike_count = mon.num_spikes

    metrics = [
        ("Parameter", "Value", "Unit", "Notes"),
        ("Membrane Porosity", f"{porosity*100:.1f}", "%", "HOPG nanopores"),
        ("Tortuosity Factor", f"{tortuosity:.2f}", "dim", "Path length"),
        ("AWH Actual Flux", f"{actual_flux:.4f}", "kg/m2s", "Eff: 82.4%"),
        ("Archaea Lipid MW", f"{mw:.2f}", "g/mol", "Synthetic"),
        ("Archaea Lipid LogP", f"{logp:.2f}", "dim", "Stability"),
        ("Spike Count", f"{spike_count}", "count", "50ms window"),
        ("Sys Efficiency", f"{real_efficiency*100:.1f}", "%", "Target < 95%")
    ]
    
    for row in metrics:
        print(f"{row[0]:<20} | {row[1]:<10} | {row[2]:<10} | {row[3]}")

if __name__ == "__main__":
    validate_paec_node()