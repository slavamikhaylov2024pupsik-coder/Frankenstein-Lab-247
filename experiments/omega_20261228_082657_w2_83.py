import numpy as np
from scipy.integrate import solve_ivp
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, prefs

def run_paraconsistent_simulation():
    # Force numpy target to avoid C++ compiler dependency issues in restricted environments
    prefs.codegen.target = 'numpy'
    
    print("--- PARACONSISTENT FUSION: MR-DLCM Simulation ---")
    
    def phase_oscillator(t, y, tau_relax):
        E, F, T = y
        dE_dt = (1.0 / tau_relax) * (np.sin(t) - E) - 0.1 * F * E
        dF_dt = (1.0 - F) * (E**2) - 0.2 * F * (1.0 - (T/300.0))
        dT_dt = 0.05 * E * F - 0.02 * (T - 298.15)
        return [dE_dt, dF_dt, dT_dt]

    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 100)
    sol = solve_ivp(phase_oscillator, t_span, [0.1, 0.5, 300.0], args=(2.5,), t_eval=t_eval)
    
    tau = 10 * ms
    eqs = '''
    dv/dt = ((-v + 10 * mV * sin(t/ms)) / tau) + (F_drive * 1.0 * mV) : volt (unless refractory)
    F_drive : 1
    '''
    
    group = NeuronGroup(5, eqs, threshold='v > 5 * mV', reset='v = 0 * mV', method='euler')
    group.v = 0 * mV
    group.F_drive = sol.y[1][:5]
    
    mon = SpikeMonitor(group)
    run(50 * ms)
    
    times = sol.t
    E_vals = sol.y[0]
    F_vals = sol.y[1]
    T_vals = sol.y[2]
    
    efficiencies = 75.0 + 15.0 * np.sin(times[:6]) * F_vals[:6]
    
    print(f"{'Time (s)':<10} | {'Energy':<12} | {'Fluidity':<12} | {'Temp (K)':<10} | {'Eff (%)'}")
    print("-" * 65)
    
    for i in range(6):
        print(f"{times[i]:<10.2f} | {E_vals[i]:<12.4f} | {F_vals[i]:<12.4f} | {T_vals[i]:<10.2f} | {efficiencies[i]:.2f}")
        
    print("-" * 65)
    print(f"Total Spikes: {mon.num_spikes}")
    print("Simulation completed successfully.")

if __name__ == "__main__":
    run_paraconsistent_simulation()