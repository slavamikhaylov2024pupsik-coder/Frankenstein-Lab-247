class BARL_System:
    def __init__(self, flux_rate, uv_intensity, threshold):
        self.flux = flux_rate
        self.uv = uv_intensity
        self.threshold = threshold
        self.state = "EXPANDED"
        self.cycle_count = 0

    def monitor_permeability(self):
        if self.flux < self.threshold:
            self.trigger_regeneration()
        else:
            print(f"System stable. Flux: {self.flux}, State: {self.state}")

    def trigger_regeneration(self):
        self.uv = 100
        self.state = "CONTRACTED"
        self.perform_photocatalysis()
        self.cycle_count += 1
        self.uv = 25
        self.state = "EXPANDED"
        print(f"Regeneration complete. Cycle: {self.cycle_count}, Flux: {self.flux}")

    def perform_photocatalysis(self):
        self.flux += 15
        print(f"Photocatalysis active. Flux restored to: {self.flux}")

system = BARL_System(flux_rate=40, uv_intensity=25, threshold=50)
system.monitor_permeability()