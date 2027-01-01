import numpy as np
from scipy.integrate import odeint

# Physical constants and parameters initialization
FARADAY_CONST = 96485.33212  # C/mol
TEMPERATURE = 315.15         # K (extremophile optimal: 42 C)
GAS_CONST = 8.314            # J/(mol*K)

def extremophile_biofuel_cell_model(y, t, conc_toxin):
    """
    Simulates the electrochemical degradation kinetics of persistent pollutants 
    by extremophilic enzymatic complexes (Saccharolobus/Halomonadaceae derivative).
    y[0]: Substrate (toxin) concentration (mmol/L)
    y[1]: Generated electrical current density (uA/cm^2)
    """
    S, I = y
    
    # Enzyme kinetics parameters (Michaelis-Menten adapted for extreme conditions)
    V_max = 2.45      # mmol/(L*s)
    K_m = 0.85        # mmol/L
    
    # Consumption rate of toxin via enzymatic oxidation
    dS_dt = - (V_max * S) / (K_m + S + 0.1 * S**2)
    
    # Current generation coupled to oxidation rate, respecting energy conservation (Efficiency < 95%)
    faradaic_efficiency = 0.88 
    electrons_per_mol = 4.0
    target_current = faradaic_efficiency * electrons_per_mol * FARADAY_CONST * abs(dS_dt) / 1000.0
    
    # Relaxation/charging dynamics of the electrochemical interface
    tau_electrode = 0.5 # seconds
    dI_dt = (target_current - I) / tau_electrode
    
    return [dS_dt, dI_dt]

def run_numerical_sweep():
    time_steps = np.linspace(0, 10, 100)
    initial_toxins = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0]  # mmol/L
    
    results = []
    print("--- EXTREMO-SENSOR MULTIVERSE SWEEP TABLE ---")
    print(f"{'Initial Toxin (mM)':<20} | {'Final Toxin (mM)':<20} | {'Max Current (uA/cm^2)':<22} | {'Energy Eff. (%)':<15}")
    print("-" * 85)
    
    for S0 in initial_toxins:
        y0 = [S0, 0.0]
        sol = odeint(extremophile_biofuel_cell_model, y0, time_steps, args=(S0,))
        
        s_final = sol[-1, 0]
        i_max = np.max(sol[:, 1])
        
        # Energy efficiency estimation based on input chemical energy vs electrical output
        chem_energy_input = S0 * 250000.0 # J/mol approximate chemical bond energy of target pollutant
        coulombic_output = np.trapz(sol[:, 1], time_steps) * 0.001 * 1.2 # Joules equivalent approx
        efficiency = min(94.9, (coulombic_output / (chem_energy_input + 1e-9)) * 100.0)
        if efficiency < 0:
            efficiency = 0.0
            
        results.append((S0, s_final, i_max, efficiency))
        print(f"{S0:<20.2f} | {s_final:<20.4f} | {i_max:<22.4f} | {efficiency:<15.2f}")
        
    print("-" * 85)
    return results

if __name__ == "__main__":
    sweep_data = run_numerical_sweep()
    
    # Spiking Neural Network (LIF) Front-End validation for signal encoding
    # Simulating Integrate-and-Fire neuron response to generated electrochemical current
    t_sim = np.linspace(0, 5, 500)
    dt = t_sim[1] - t_sim[0]
    V_rest = -70.0  # mV
    V_thresh = -50.0 # mV
    V_reset = -65.0 # mV
    membrane_tau = 0.02 # s
    
    # Using current from the 5.0 mM simulation run
    sample_current = np.interp(t_sim, np.linspace(0, 10, 100), [x[1] for x in odeint(extremophile_biofuel_cell_model, [5.0, 0.0], np.linspace(0, 10, 100), args=(5.0,))])
    
    v_mem = V_rest * np.ones_like(t_sim)
    spikes = []
    
    v = V_rest
    for idx, i_val in enumerate(sample_current):
        dv = (-(v - V_rest) + 0.5 * i_val) * (dt / membrane_tau)
        v += dv
        if v >= V_thresh:
            spikes.append(t_sim[idx])
            v = V_reset
        v_mem[idx] = v

    print(f"Spike-Encoded Neural Interface: Generated {len(spikes)} spikes in response to extremophile sensor current stream.")