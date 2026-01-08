# modules/base_module.py
import torch

class BaseModule:
    def __init__(self, name, neurons_count):
        # name: Name module
        # neurons_count: How many neurons brain this module controls

        self.name = name
        self.neuron_count = neurons_count
        self.enabled = True

        # Range address in global brain
        self.neuron_range = (0, 0)

        # What device (GPU/CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def connect(self, start_index, end_index):
        # This method need for Manager say where his neurons put
        
        self.neuron_range = (start_index, end_index)

        if (end_index - start_index) != self.neuron_count:
            raise ValueError(f"Module {self.name}: range mismatch!")

    def get_input_current(self) -> torch.Tensor:
        # FOR SENSORS
        # Need return tensor flow size [neuron_count]
        # If module off or don't sensor - return zeros

        return torch.zeros(self.neuron_count, device=self.device)

    def process_output_spikes(self, fired_mask):
        # FOR MOTORS
        # Get mask spikes (True/False) the part of the brain for which the module is responsible
        pass

    @property
    def is_input(self):
        return True