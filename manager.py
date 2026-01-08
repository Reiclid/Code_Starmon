# manager.py

import torch
import time
import os
import sys
from core.brain import BrainCore
from core.endocrine import EndocrineSystem

from modules.base_module import BaseModule


class CortexManager:
    def __init__(self):
        self.modules = []
        self.total_neurons_used = 0
        self.brain = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.endocrine = EndocrineSystem()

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

        self.brain.init_spatial_connectivity()
        self.input_buffer = torch.zeros(total_size, device=self.device)

    def _display_dashboard(self, step, ips, num_fired, total_neurons, max_weight):
        """
        Малює красиву статистику в консолі.
        """
        # Відсоток активних нейронів
        act_pct = (num_fired / total_neurons) * 100
        
        # Малюємо ASCII бар активності
        bar_len = 30
        filled_len = int(bar_len * act_pct / 100 * 5) # *5 для масштабу, щоб було видно дрібну активність
        if filled_len > bar_len: filled_len = bar_len
        bar = "█" * filled_len + "░" * (bar_len - filled_len)

        hormones = self.brain.hormones
        def draw_h_bar(val):
            bars = int(val * 10)
            return "█" * bars + "░" * (10 - bars)
        
        # Очищення екрану (працює на Windows 'cls' і Unix 'clear')
        # Щоб не миготіло надто сильно, можна виводити рідше, або використовувати курсор
        # Але для простоти поки що просто друкуємо поверх
        os.system('cls' if os.name == 'nt' else 'clear')
        
        print(f"--- 🧠 ASTRIMON BRAIN MONITOR [Step: {step}] ---")
        print(f"🚀 Speed:      {ips:.1f} IPS")
        print(f"⚡ Activity:   {num_fired} ({act_pct:.2f}%)")
        print(f"🏋️ Max Weight: {max_weight:.4f}")
        print("-" * 20)
        print(f"🍭 Dopamine:   [{draw_h_bar(hormones['dopamine'])}] {hormones['dopamine']:.2f}")
        print(f"🔥 Adrenaline: [{draw_h_bar(hormones['adrenaline'])}] {hormones['adrenaline']:.2f}")
        print(f"💊 Serotonin:  [{draw_h_bar(hormones['serotonin'])}] {hormones['serotonin']:.2f}")
        print("-" * 40)
        print("Натисни Ctrl+C для зупинки")

    def run(self, steps=1000):
        # General cycle symulation
        if self.brain is None:
            raise Exception("Мозок не побудовано! Викличте build_brain()")

        print("🚀 Запуск симуляції...")
        last_time = time.time()
        step_counter = 0
        ips = 0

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
            num_fired = fired_mask.sum().item()

            # hormones update
            current_hormones = self.endocrine.update(num_fired, self.brain.N)

            self.brain.update_hormones(current_hormones)

            # Reaction (MOTOR OUTPUT)
            for module in self.modules:
                if not module.is_input:
                    idx_start, idx_end = module.neuron_range
                    module.process_output(fired_mask[idx_start:idx_end])
        
            # --- СТАТИСТИКА ---
            step_counter += 1
            curr_time = time.time()
            if curr_time - last_time >= 0.1: # Оновлюємо кожні 0.5 сек
                ips = step_counter / (curr_time - last_time)
                step_counter = 0
                last_time = curr_time
                
                # Рахуємо, скільки нейронів стрільнуло
                num_fired = fired_mask.sum().item()

                max_w = self.brain.get_max_weight()
                self._display_dashboard(step, ips, num_fired, self.brain.N, max_w)

        print(f"🏁 Завершено.")

