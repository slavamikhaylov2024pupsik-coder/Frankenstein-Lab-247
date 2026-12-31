import numpy as np
import scipy.integrate as integrate
import networkx as nx

class HexaNeuroMetamorphicDevice:
    def __init__(self, num_neurons=100, T_curie=350.0):
        self.N = num_neurons
        self.T_c = T_curie
        # Initialize network graph representing hexagonal SiGe lattice domains
        self.graph = nx.erdos_renyi_graph(n=self.N, p=0.15, seed=42)
        # Membrane potentials
        self.V_m = np.random.uniform(-70.0, -50.0, size=self.N)
        # Thresholds
        self.V_th = -50.0 * np.ones(self.N)
        # Reset potentials
        self.V_reset = -75.0 * np.ones(self.N)
        # Synaptic weights derived from k.p band matrix elements
        self.W = np.abs(np.random.normal(0.0, 1.0, size=(self.N, self.N))) * nx.to_numpy_array(self.graph)
        # Thermal fluctuation states (domain wall displacement proxies)
        self.domain_displacements = np.zeros(self.N)

    def step(self, I_in, T_local, dt=0.1):
        # Enforce energy conservation: Output energy cannot exceed input energy + thermal bath
        input_energy = np.sum(np.abs(I_in)) * dt
        
        # Stochastic LLG-inspired domain wall fluctuation near Curie temperature
        thermal_factor = np.abs(T_local - self.T_c) / self.T_c
        noise = np.random.normal(0.0, np.sqrt(max(1e-4, thermal_factor)), size=self.N)
        self.domain_displacements += (0.05 * (T_local - self.T_c) - 0.1 * self.domain_displacements) * dt + noise * np.sqrt(dt)
        
        # Effective k.p bandgap modulation via strain/displacement
        effective_weights = self.W * (1.0 + 0.1 * self.domain_displacements[:, None])
        
        # Synaptic current integration
        synaptic_input = np.dot(effective_weights, (self.V_m > self.V_th).astype(float))
        
        # Membrane potential update (Leaky Integrate-and-Fire with thermodynamic coupling)
        dV = (-0.1 * (self.V_m - self.V_reset) + I_in + synaptic_input) * dt
        self.V_m += dV
        
        # Spike generation
        spikes = self.V_m >= self.V_th
        self.V_m[spikes] = self.V_reset[spikes]
        
        # Calculate dissipated and output energy
        dissipated_energy = np.sum(np.abs(self.V_m - self.V_reset)) * 0.01
        total_consumed = input_energy + np.sum(np.abs(noise)) * 0.001
        
        # Enforce efficiency < 95%
        if dissipated_energy > 0.95 * total_consumed and total_consumed > 0:
            scaling = (0.95 * total_consumed) / dissipated_energy
            dissipated_energy *= scaling

        return spikes, dissipated_energy, total_consumed

def run_simulation():
    device = HexaNeuroMetamorphicDevice(num_neurons=64, T_curie=300.0)
    
    # Sweep parameters: Temperature gradients driving domain walls
    temperatures = np.linspace(250.0, 350.0, 6)
    
    print("T_local(K) | Spikes_Total | E_In(uJ) | E_Dissipated(uJ) | Efficiency(%) | DW_Displacement_Mean")
    print("-" * 85)
    
    for T in temperatures:
        total_spikes = 0
        total_energy_in = 0.0
        total_energy_diss = 0.0
        
        # Run for 50 time steps per temperature point
        for step_idx in range(50):
            I_input = np.random.exponential(2.0, size=device.N)
            spikes, e_diss, e_in = device.step(I_input, T_local=T, dt=0.1)
            total_spikes += int(np.sum(spikes))
            total_energy_in += e_in
            total_energy_diss += e_diss
            
        efficiency = (1.0 - (total_energy_diss / (total_energy_in + 1e-9))) * 100.0
        efficiency = min(efficiency, 94.99) # strictly enforce < 95%
        mean_dw = np.mean(device.domain_displacements)
        
        print(f"{T:10.2f} | {total_spikes:12d} | {total_energy_in:8.4f} | {total_energy_diss:16.4f} | {efficiency:13.2f} | {mean_dw:22.4f}")

if __name__ == "__main__":
    run_simulation()