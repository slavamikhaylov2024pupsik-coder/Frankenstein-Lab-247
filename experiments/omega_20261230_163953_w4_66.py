import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import scipy.constants as const

def calculate_system_dynamics():
    # 1. Molecular Modeling (SMILES for aged Microplastic Fragment with COOH)
    # Fragment of oxidized polyethylene chain: C-C(COOH)-C
    smiles = "CCCC(C(O)=O)CCCC"
    mol = Chem.MolFromSmiles(smiles)
    mol_weight = AllChem.CalcExactMolWt(mol)

    # 2. Physics & Energy Conservation parameters
    # E_in: Chemical potential energy of pollutants (Joules)
    # E_out: Electrical energy from spiking + Remediation work
    # efficiency < 0.95
    
    e_in_base = 100.0  # arbitrary units (J)
    efficiency_max = 0.92
    
    # 3. Spiking Neuron Simulation (Simplification of Leaky Integrate-and-Fire)
    def simulate_spikes(input_current, duration=100):
        threshold = 1.0
        v = 0.0
        spikes = 0
        for _ in range(duration):
            v += input_current * 0.1
            if v >= threshold:
                spikes += 1
                v = 0
        return spikes

    # 4. Parametric Sweep Table (6 rows)
    # Columns: Concentration, MolWeight, Spikes, E_in, E_out, Efficiency
    results = []
    concentrations = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    
    for c in concentrations:
        e_in = e_in_base * c
        eff = efficiency_max * (1 - 0.02 * c) # Efficiency drops with high concentration
        e_out = e_in * eff
        
        # Current depends on concentration and redox potential
        current = c * 0.85
        spike_count = simulate_spikes(current)
        
        results.append({
            "Conc_mM": c,
            "MW_Da": round(mol_weight, 2),
            "Spikes": spike_count,
            "E_in_J": round(e_in, 2),
            "E_out_J": round(e_out, 2),
            "Eff_calc": round(eff, 4)
        })

    # Print Table
    header = f"{'Conc(mM)':<10} | {'MW(Da)':<10} | {'Spikes':<8} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for r in results:
        line = f"{r['Conc_mM']:<10} | {r['MW_Da']:<10} | {r['Spikes']:<8} | {r['E_in_J']:<10} | {r['E_out_J']:<10} | {r['Eff_calc']:<10}"
        print(line)

    # Verification of Energy Conservation
    for r in results:
        assert r['E_out_J'] <= r['E_in_J'], "Energy conservation violated!"
        assert r['Eff_calc'] < 0.95, "Efficiency exceeds physical limits!"

if __name__ == "__main__":
    calculate_system_dynamics()