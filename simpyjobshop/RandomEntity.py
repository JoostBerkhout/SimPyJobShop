from pyjobshop import Job, Task
from simpyjobshop.DiscreteRV import DiscreteRV

EntityDistributions = dict[str, DiscreteRV] | dict[tuple[int, int], DiscreteRV]


class RandomEntity:
    """Represents a PyJobShop entity and its random attributes. It allows
    to set realizations of the random attributes in the PyJobShop entity."""

    def __init__(
        self,
        entity: Job | Task | dict[tuple[int, int], int],
        distributions: EntityDistributions,
    ):
        """
        Parameters
        ----------
        entity : Job | Task | dict
            A PyJobShop entity whose attributes should be randomized.
            TODO: I do not like that there is a dict here. Maybe create a
                separate class for setup times? Or use a setup_times type?
                Alternatively, use a generic Entity type that can access a
                Job, Task and dict in a uniform way?
        distributions : EntityDistributions
            Maps entity's attribute names or dict keys to their distributions.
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
        to all corresponding entity values."""
        for key, dist in self.distributions.items():
            fun_result = int(func(dist))
            if isinstance(self.entity, dict):
                self.entity[key] = fun_result
            else:
                setattr(self.entity, key, fun_result)


class RandomJob(RandomEntity):
    """Wrapper for a PyJobShop Job with random attributes."""

    def __init__(self, job: Job, distributions: dict[str, DiscreteRV]):
        super().__init__(job, distributions)


class RandomTask(RandomEntity):
    """Wrapper for a PyJobShop Task with random attributes."""

    def __init__(self, task: Task, distributions: dict[str, DiscreteRV]):
        super().__init__(task, distributions)


class RandomSetupTimes(RandomEntity):
    """Wrapper for a setup times dictionary with random values."""

    def __init__(
        self,
        setup_times: dict[tuple[int, int], int],
        distributions: dict[tuple[int, int], DiscreteRV],
    ):
        super().__init__(setup_times, distributions)
