import numpy as np

class EndocrineSystem:
    def __init__(self):
        self.levels = {
            'dopamine': 0.1,      # Motivation
            'adrenaline': 0.0,    # Sensetive
            'serotonin': 0.0,     # Pain
            'acetylcholine': 0.5, # focus
        }

        self.avg_activity = 0.0
        self.sensitivity = 2.0
        
    def update(self, current_spikes, total_neurons):
        
        act_pct = current_spikes / total_neurons

        self.avg_activity = 0.95 * self.avg_activity + 0.05 * act_pct

        # logic

        # ADRENALIN
        diff = act_pct - self.avg_activity
        if diff > 0.05:
            self.levels['adrenaline'] += 0.1

        self.levels['adrenaline'] *= 0.98

        # SEROTONIN
        if act_pct > 0.20:
            self.levels['serotonin'] += 0.05
        else:
            self.levels['serotonin'] *= 0.95

        # DOPAMINE
        if 0.05 < act_pct < 0.15:
            if self.levels['adrenaline'] < 0.2:
                self.levels['dopamine'] += 0.01

        self.levels['dopamine'] *= 0.99

        for k in self.levels:
            self.levels[k] = max(0.0, min(1.0, self.levels[k]))

        return self.levels



