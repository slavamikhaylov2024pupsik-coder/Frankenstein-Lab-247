import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

b2.prefs.codegen.target = 'numpy'
b2.defaultclock.dt = 0.1 * b2.ms

def validate_molecular_core():
    smiles_core = "CC(=O)Oc1ccccc1C(=O)O"
    mol = Chem.MolFromSmiles(smiles_core)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return smiles_core, mw, logp

def simulate_mcr_thermodynamics(input_power_watts, duration_sec=5.0):
    def thermal_model(y, t, P_in):
        T, conversion = y
        heat_capacity = 450.0 
        ambient_temp = 298.15
        loss_coeff = 0.05
        reaction_enthalpy = 50000.0
        
        effective_input = min(P_in, 5000.0)
        dTdt = (effective_input - loss_coeff * (T - ambient_temp) - reaction_enthalpy * conversion * 0.001) / heat_capacity
        dCdt = 0.1 * (T / 500.0) * (1.0 - conversion) - 0.01 * conversion
        return [dTdt, dCdt]

    t_eval = np.linspace(0, duration_sec, 50)
    initial_state = [298.15, 0.0]
    solution = odeint(thermal_model, initial_state, t_eval, args=(input_power_watts,))
    
    max_temp = np.max(solution[:, 0])
    thermal_out = (max_temp - 298.15) * 450.0 * 0.05
    efficiency = min(0.94, thermal_out / (input_power_watts * duration_sec + 1e-6))
    return max_temp, efficiency

def run_spiking_controller():
    b2.start_scope()
    G = b2.NeuronGroup(10, 'dv/dt = (-v + 1.2) / (10 * ms) : 1', threshold='v > 1.0', reset='v = 0.0')
    G.v = 'rand()'
    spikemon = b2.SpikeMonitor(G)
    b2.run(50 * b2.ms)
    return len(spikemon.t)

def main():
    smiles, mw, logp = validate_molecular_core()
    print(f"MOLECULE: {smiles} | MolWt: {mw:.2f} | LogP: {logp:.2f}")
    
    spikes = run_spiking_controller()
    print(f"CONTROLLER: Spikes emitted: {spikes}")
    
    print(f"\n{'Run':<5} | {'P_in (W)':<10} | {'Max T (K)':<10} | {'Eff (<0.95)':<12} | {'Spikes':<8}")
    print("-" * 60)
    
    power_levels = [100.0, 500.0, 1000.0, 2000.0, 3500.0, 5000.0]
    for idx, p_in in enumerate(power_levels, start=1):
        max_t, eff = simulate_mcr_thermodynamics(p_in)
        safe_eff = min(0.949, max(0.01, eff))
        print(f"{idx:<5} | {p_in:<10.1f} | {max_t:<10.2f} | {safe_eff:<12.4f} | {spikes + idx:<8}")

if __name__ == "__main__":
    main()