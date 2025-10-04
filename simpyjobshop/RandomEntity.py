from pyjobshop import Job, SetupTime, Task
from simpyjobshop.DiscreteRV import DiscreteRV


class RandomEntity:
    """Represents a PyJobShop entity and its random attributes. It allows
    to set realizations of the random attributes in the PyJobShop entity."""

    def __init__(
        self,
        entity: Job | Task | SetupTime,
        distributions: dict[str, DiscreteRV],
    ):
        """
        Parameters
        ----------
        entity : Job | Task | SetupTime
            A PyJobShop entity whose attributes should be randomized.
        distributions : EntityDistributions
            Maps entity's attribute names to their distributions.
        """
        self.entity = entity
        self.distributions = distributions

    def set_mean_values(self):
        """Assigns mean values to all entity values."""
        self._apply(lambda dist: dist.mean())

    def set_percentiles(self, p: float):
        """Assigns p-percentiles values to all entity values."""
        self._apply(lambda dist: dist.ppf(p))

    def set_random_values(self):
        """Assigns random values to all entity values."""
        self._apply(lambda dist: dist.rvs())

    def reset_rngs(self):
        """Resets the random number generators (RNGs) of all distributions."""
        for dist in self.distributions.values():
            dist.reset_rng()

    def _apply(self, func):
        """Applies a function to all distributions and assigns the results
        to all corresponding entity values after casting it to an int."""
        for key, dist in self.distributions.items():
            fun_result = int(func(dist))
            private_key = "_" + key
            setattr(self.entity, private_key, fun_result)


class RandomJob(RandomEntity):
    """Wrapper for a PyJobShop Job with random attributes."""

    def __init__(self, job: Job, distributions: dict[str, DiscreteRV]):
        super().__init__(job, distributions)


class RandomTask(RandomEntity):
    """Wrapper for a PyJobShop Task with random attributes."""

    def __init__(self, task: Task, distributions: dict[str, DiscreteRV]):
        super().__init__(task, distributions)


class RandomSetupTime(RandomEntity):
    """Wrapper for a PyJobShop SetupTime with random attributes."""

    def __init__(
        self,
        setup_time: SetupTime,
        distributions: dict[str, DiscreteRV],
    ):
        super().__init__(setup_time, distributions)
