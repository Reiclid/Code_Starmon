import torch
from modules.base_module import BaseModule

class NoiseGenerator(BaseModule):
    def __init__(self, name, neurons_count, intensity=10.0):
        super().__init__(name, neurons_count)
        self.intensity = intensity

    def get_input_current(self):
        if not self.enabled:
            return super().get_input_current()

        # Generate random flow for each neurons
        # rand return for 0 to 1, multiply in intensity
        noise = torch.rand(self.neuron_count, device=self.device) * self.intensity

        # Only 20% neurons get flow
        mask = (torch.rand(self.neuron_count, device=self.device) > 0.8).float()

        return noise * mask