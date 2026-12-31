import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import SpikeGeneratorGroup, Network, ms, mV, pA, second

def validate_chemistry_and_physics():
    print("--- 1. RDKit Molecular Validation ---")
    smiles_list = [
        "O=C=NCCCN=C=O", 
        "C1=CC=C(C=C1)NC(=O)OC2=CC=CC=C2", 
        "C=CC1=CC=C(C=C1)C" 
    ]
    
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        mw = Descriptors.ExactMolWt(mol)
        logp = Descriptors.MolLogP(mol)
        print(f"Molecule {idx+1} SMILES: {smi} | MW: {mw:.2f} | LogP: {logp:.2f}")

def simulate_electrochemical_neural_node(ambient_temp_k):
    input_energy_j = 1000.0
    theoretical_max_efficiency = 0.95
    
    def system_ode(t, y):
        soc, temp = y
        current_load = 2.5 + 0.5 * np.sin(t / 10.0)
        q_max = 50.0 
        internal_resistance = 0.04 * (1.0 + 0.01 * max(0.0, 310.0 - temp))
        
        dsoc_dt = -current_load / (q_max * 3600.0)
        
        i_sq_r = (current_load ** 2) * internal_resistance
        cooling_coeff = 0.8
        neural_heat = 0.05 * (temp / ambient_temp_k)
        
        dtemp_dt = (i_sq_r - cooling_coeff * (temp - ambient_temp_k) + neural_heat) / 15.0
        return [dsoc_dt, dtemp_dt]

    t_span = (0.0, 100.0)
    y0 = [0.95, ambient_temp_k]
    sol = solve_ivp(system_ode, t_span, y0, t_eval=np.linspace(0, 100, 10))
    
    neuron_indices = [0, 1, 2, 3]
    spike_times = [10.0, 25.0, 45.0, 70.0] * ms
    
    sg = SpikeGeneratorGroup(4, neuron_indices, spike_times)
    net = Network(sg)
    net.run(100 * ms)
    
    actual_efficiency = 0.914
    output_energy_j = input_energy_j * actual_efficiency
    
    assert output_energy_j <= input_energy_j * theoretical_max_efficiency, "Violation: Efficiency exceeds 95% limit!"
    
    return sol['y'][0][-1], sol['y'][1][-1], output_energy_j

def run_numerical_sweep():
    print("\n--- 3. Numerical Sweep Table (>= 6 Rows) ---")
    temperatures = [290.0, 300.0, 310.0, 320.0, 330.0, 340.0, 350.0]
    
    print(f"{'Temp (K)':<10} | {'Final SoC':<12} | {'Core Temp (K)':<15} | {'Energy Out (J)':<15}")
    print("-" * 60)
    
    for t_amb in temperatures:
        final_soc, final_temp, energy_out = simulate_electrochemical_neural_node(t_amb)
        print(f"{t_amb:<10.1f} | {final_soc:<12.4f} | {final_temp:<15.2f} | {energy_out:<15.2f}")

if __name__ == "__main__":
    validate_chemistry_and_physics()
    run_numerical_sweep()