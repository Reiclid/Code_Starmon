import torch
import time
from core.brain import BrainCore

from modules.base_module import BaseModule

class DebugGrafics:
    def __init__(self):
        self.rows = []
        pass
        
    def addDebug(self, text):
        self.rows.append(text)

    def writeAll(self):
        for row in self.rows:
            print("\n")
            print("----------------------------")
            print(row)

class CortexBuilder:
    def __init__(self):
        self.modules = []
        self.total_neurons_used = 0
        self.brain = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Buffer input flow (sum all sensors)
        self.input_buffer = None

    def add_module(self, module):
        # Registry module and allocates a place for it in the brain
        # module: object class what inherited from BaseModel

        # Ask ther module, how many neirons he need
        neurons_count = module.neuron_count

        start_index = self.total_neurons_used
        end_index = start_index + neurons_count

        module.connect(start_index, end_index)

        self.modules.append(module)

        self.total_neurons_used += neurons_count

        print(f"🔌 Підключено модуль '{module.name}': нейрони {start_index} -> {end_index}")

    def build_brain(self):
        # Create Brain
        # Add some free neirons for mind
        # Default 80% - it's memory, dont connect to modules

        hidden_cortex_size = int(self.total_neurons_used * 4)
        total_size = self.total_neurons_used + hidden_cortex_size

        print(f"🏗️ Будуємо мозок: {self.total_neurons_used} сенсорних + {hidden_cortex_size} прихованих = {total_size} всього.")
        
        self.brain = BrainCore(total_size, device=self.device)

        self.input_buffer = torch.zeros(total_size, device=self.device)

    def run(self, steps=1000):
        # General cycle symulation
        if self.brain is None:
            raise Exception("Мозок не побудовано! Викличте build_brain()")

        print("🚀 Запуск симуляції...")
        start_time = time.time()

        for step in range(steps):
            # Reset input buffer 
            self.input_buffer.zero_()

            # collect Data (SENSORY INPUT)
            for module in self.modules:
                if module.is_input:
                    # Module return tensor flow and his indexes
                    local_current = module.get_input_current()

                    # Insert flow in general buffer in correct indexes
                    idx_start, idx_end = module.neuron_range
                    self.input_buffer[idx_start:idx_end] += local_current

            # BRAIN STEP
            # Pass all it flow in brain
            fired_mask = self.brain.step(self.input_buffer)

            # Reaction (MOTOR OUTPUT)
            for module in self.modules:
                if not module.is_input:
                    idx_start, idx_end = module.neuron_range
                    module.process_output(fired_mask[idx_start:idx_end])
        
        end_time = time.time
        print(f"🏁 Завершено. {steps} кроків за {end_time - start_time:.4f} сек.")

