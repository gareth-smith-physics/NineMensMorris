"""
File: misc/timer.py
Gareth Smith, 2025

Lightweight hierarchical timing utility for profiling block execution times.

Each Timer tracks:
  • Total time spent since creation
  • Per-step cumulative and mean durations
  • Optional subtimers for hierarchical timing

Usage:
    t = Timer("MainLoop")
    ...
    t.Start()
    ...
    t.Step("Expansion")
    ...
    t.Step("Backprop")
    ...
    t.Print()

Subtimers can be attached to organize nested timings:
    subt = Timer("NetworkEval")
    t.AddSubtimer(subt)
"""

from time import perf_counter


# ------------------
# Timer class
# ------------------

class Timer:
    """
    Simple performance timer with per-step accumulation and optional subtimers.
    """

    def __init__(self,name):
        self.name = name
        self.start_time = perf_counter()
        self.last_time = self.start_time
        self.time_per_step: dict[str, float] = {}
        self.count_per_step: dict[str, int] = {}
        self.subtimers: list[Timer] = []


    # --- Basic controls

    def AddSubtimer(self, timer:"Timer" ) -> None:
        """Attach a subtimer for nested profiling output."""
        self.subtimers.append(timer)

    def Start(self) -> None:
        """Reset timing baseline to current time."""
        self.last_time = perf_counter()


    # --- Step updates

    def Step(self, name:str) -> None:
        """
        Record elapsed time since last Step/Start under a given label.
        Accumulates total and count statistics for mean timing output.
        """
        now = perf_counter()
        elapsed = now - self.last_time
        if name in self.time_per_step:
            self.time_per_step[name] += elapsed
            self.count_per_step[name] += 1
        else:
            self.time_per_step[name] = elapsed
            self.count_per_step[name] = 1
        self.last_time = now

    def StepTime(self,name:str,elapsed) -> None:
        """
        Add a precomputed elapsed time directly to a given label.
        Useful when timing is measured externally.
        """
        if name in self.time_per_step:
            self.time_per_step[name] += elapsed
            self.count_per_step[name] += 1
        else:
            self.time_per_step[name] = elapsed
            self.count_per_step[name] = 1


    # --- Reporting

    def Print(self) -> None:
        """Pretty-print total and mean times for each recorded step."""
        print("vvvvvvvvvvvvvvvvvv")
        ml = max([len(k) for k in self.time_per_step.keys()]) + len(self.name)
        for name in self.time_per_step.keys():
            print(f'({(self.name + ": " + name+"):").ljust(ml+2)} Total = {self.time_per_step[name]:.3g} s, mean = {(self.time_per_step[name]/self.count_per_step[name])*1000:.3g} ms')
        print(f'{self.name} Total: {perf_counter()-self.start_time} s')
        for subtimer in self.subtimers:
            mls = max([len(k) for k in subtimer.time_per_step.keys()]) + len(subtimer.name)
            for name in subtimer.time_per_step.keys():
                print(f'   ({(subtimer.name + ": " + name+"):").ljust(mls+2)} Total = {subtimer.time_per_step[name]:.3g} s, mean = {(subtimer.time_per_step[name]/subtimer.count_per_step[name])*1000:.3g} ms')
            print(f'   {subtimer.name} Total: {sum(subtimer.time_per_step.values())} s')
        print("^^^^^^^^^^^^^^^^^^")


# ------------------
# Global shared timer
# ------------------

the_timer = Timer("the_timer")