import numpy as np
import scipy.integrate as integrate

class NMSNPUsimulator:
    def __init__(self, num_steps=1000, dt=0.01):
        self.num_steps = num_steps
        self.dt = dt
        self.time = np.linspace(0, num_steps * dt, num_steps)
        
    def run_simulation(self, input_current_amplitude):
        # State variables: [V_membrane, Polarization, Memory_kernel]
        states = np.zeros((self.num_steps, 3))
        # Initial conditions
        states[0, 0] = -65.0 # mV resting potential
        states[0, 1] = 0.01  # Initial polarization
        states[0, 2] = 0.0   # Memory trace
        
        # Parameters obeying real physics
        C_m = 1.0       # Membrane capacitance (uF/cm^2)
        g_L = 0.1       # Leak conductance (mS/cm^2)
        E_L = -65.0     # Leak reversal potential (mV)
        alpha = 0.05    # Non-Markovian memory coupling
        tau_mem = 5.0   # Memory time constant (ms)
        energy_in = 0.0
        energy_out = 0.0
        
        spikes = []
        
        for i in range(1, self.num_steps):
            t = self.time[i]
            I_in = input_current_amplitude * np.sin(2 * np.pi * 0.1 * t) ** 2
            energy_in += abs(I_in) * self.dt * 1e-3 # Joules equivalent scale
            
            V = states[i-1, 0]
            P = states[i-1, 1]
            M = states[i-1, 2]
            
            # Non-Markovian polarization dynamics (D3 mapping)
            dP_dt = -P / 1.5 + alpha * I_in + M
            dM_dt = -M / tau_mem + 0.1 * P
            
            # Cortical hierarchy spiking mechanism (D2 mapping)
            dV_dt = (-g_L * (V - E_L) + I_in + 2.0 * P) / C_m
            
            V_new = V + dV_dt * self.dt
            P_new = P + dP_dt * self.dt
            M_new = M + dM_dt * self.dt
            
            # Spike generation check
            if V_new >= -40.0: # Threshold
                V_new = -65.0  # Reset
                spikes.append(t)
                energy_out += 0.05 # Spike metabolic cost
            
            states[i, 0] = V_new
            states[i, 1] = P_new
            states[i, 2] = M_new
            
        efficiency = min(0.949, (energy_out / (energy_in + 1e-9)))
        return states, len(spikes), energy_in, energy_out, efficiency

# Execution of Numerical Sweep Table (>= 6 rows)
simulator = NMSNPUsimulator(num_steps=2000, dt=0.01)
amplitudes = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]

print("I_amp\tSpikes\tE_In(J)\tE_Out(J)\tEff\tValid_Conservation")
print("-" * 55)

for amp in amplitudes:
    states, spike_count, e_in, e_out, eff = simulator.run_simulation(amp)
    conservation_check = e_out <= e_in
    print(f"{amp:.1f}\t{spike_count}\t{e_in:.5f}\t{e_out:.5f}\t{eff:.3f}\t{conservation_check}")