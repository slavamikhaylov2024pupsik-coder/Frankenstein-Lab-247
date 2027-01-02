import numpy as np
import scipy.integrate as integrate
import networkx as nx

class TBENReactorSimulation:
    def __init__(self, initial_substrate_conc: float, applied_potential: float, temperature: float):
        self.S = initial_substrate_conc
        self.E = applied_potential
        self.T = temperature
        self.k_cat = 2.5
        self.K_m = 1.5
        self.Faraday = 96485.33212
        self.n_electrons = 4
        self.max_efficiency = 0.85

    def degradation_rate(self, t, y):
        s = y[0]
        activation_term = 1.0 + 0.5 * self.E * (self.T / 300.0)
        v = (self.k_cat * activation_term * s) / (self.K_m + s + 1e-6)
        ds_dt = -v
        return [ds_dt]

    def run_sweep(self):
        time_span = (0, 100)
        t_eval = np.linspace(0, 100, 7)
        results = []
        
        for pot in np.linspace(0.1, 1.0, 7):
            self.E = pot
            sol = integrate.solve_ivp(self.degradation_rate, time_span, [self.S], t_eval=t_eval)
            final_s = sol.y[0][-1]
            converted = self.S - final_s
            energy_in = pot * self.Faraday * self.n_electrons * (converted / 1e6)
            energy_out_theoretical = converted * 0.001 
            energy_out = min(energy_out_theoretical, energy_in * self.max_efficiency)
            efficiency = (energy_out / (energy_in + 1e-9)) * 100.0
            results.append((pot, final_s, energy_in, energy_out, efficiency))
        return results

if __name__ == "__main__":
    sim = TBENReactorSimulation(initial_substrate_conc=50.0, applied_potential=0.5, temperature=333.15)
    sweep_data = sim.run_sweep()
    
    print("Potential(V) | Final_Substrate(uM) | Energy_In(J) | Energy_Out(J) | Efficiency(%)")
    print("-" * 75)
    for row in sweep_data:
        print(f"{row[0]:11.2f} | {row[1]:19.4f} | {row[2]:12.6f} | {row[3]:13.6f} | {row[4]:13.2f}")
        
    G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
    if nx.is_connected(G):
        print("Network topology: Connected")
    else:
        print("Network topology: Disconnected")