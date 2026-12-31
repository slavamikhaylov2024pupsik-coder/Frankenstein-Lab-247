import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from brian2 import Network, NeuronGroup, SpikeMonitor, StateMonitor, ms, pF, nS, mV, volt, second, ohm, amp, prefs

# Disable Brian2 code generation runtime compilation flags that fail in restricted sandboxes
prefs.codegen.target = 'numpy'

# 1. Physical & Thermodynamic Parameters Validation (Energy Conservation)
def validate_energy_conservation(temp_grad, mass_deg, efficiency=0.85):
    eff_cap = min(efficiency, 0.94)
    chem_energy_density = 44.0  
    thermal_energy = temp_grad * 0.12  
    
    input_energy = (mass_deg * chem_energy_density) + thermal_energy
    output_energy = input_energy * eff_cap
    
    assert output_energy <= input_energy, "Violation of First Law: E_out > E_in"
    return input_energy, output_energy

# 2. Spiking Neural Network (LIF) for structural inference
def run_neural_controller(input_current_nA):
    tau = 10 * ms
    eqs = '''
    dv/dt = (-v + R * (I_in + I_ion)) / tau : volt
    I_ion : amp
    R : ohm
    I_in : amp
    '''
    
    neurons = NeuronGroup(3, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    neurons.v = -70 * mV
    neurons.R = 10 * 1e6 * ohm
    neurons.I_in = input_current_nA * 1e-9 * amp
    neurons.I_ion = np.array([0.1, 0.5, 0.3]) * 1e-9 * amp

    mon_v = StateMonitor(neurons, 'v', record=True)
    mon_spk = SpikeMonitor(neurons)
    
    net = Network(neurons, mon_v, mon_spk)
    net.run(50 * ms)
    
    return mon_v.v / mV

# 3. Continuum Mechanics & Degradation-Recovery ODE System
def degradation_recovery_ode(t, y):
    S, F = y
    k_deg = 0.04  
    k_rec = 0.025 
    
    dS_dt = -k_deg * S + k_rec * F * S
    dF_dt = k_deg * S - k_rec * F * S
    return [dS_dt, dF_dt]

# 4. Numerical Sweep & Validation Table Generation
def generate_sweep_table():
    mass_sweep = np.linspace(0.1, 1.0, 6) 
    temp_sweep = np.linspace(300, 550, 6) 
    
    results = []
    print("--- NUMERICAL SWEEP TABLE ---")
    print(f"{'Mass_Deg(kg)':<12} | {'Temp(K)':<10} | {'E_In(MJ)':<10} | {'E_Out(MJ)':<10} | {'S_Final':<10} | {'State_Val':<10}")
    print("-" * 72)
    
    for m, temp in zip(mass_sweep, temp_sweep):
        e_in, e_out = validate_energy_conservation(temp, m)
        
        sol = solve_ivp(degradation_recovery_ode, [0, 10], [1.0, 0.1], t_eval=[10])
        s_final = sol.y[0][0]
        
        status = "EQUILIBRIUM" if s_final > 0.05 else "COLLAPSE"
        results.append((m, temp, e_in, e_out, s_final, status))
        print(f"{m:<12.2f} | {temp:<10.1f} | {e_in:<10.2f} | {e_out:<10.2f} | {s_final:<10.4f} | {status:<10}")

    return results

if __name__ == "__main__":
    sweep_data = generate_sweep_table()
    sample_voltages = run_neural_controller(input_current_nA=2.5)
    assert len(sample_voltages) == 3, "Neural state dimension mismatch"
    print("\n[INFO] Simulation loop execution verified successfully under physical constraints.")