"""Crossover participation shared by the search engines."""


class CrossoverSelectionCounter:
    def __init__(self):
        self.reset()

    def reset(self):
        self._counter = 0

    def incr(self):
        self._counter += 1

    def __call__(self):
        return self._counter


class CrossoverParticipant:
    __slots__ = ()

    def incr_counter(self, incr_val: int = 1):
        for _ in range(incr_val):
            self.crossover_selected_times.incr()

    def crossover_times(self):
        return self.crossover_selected_times()

    def reset_counter(self):
        self.crossover_selected_times.reset()
