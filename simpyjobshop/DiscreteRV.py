import numpy as np
from scipy.stats import poisson, rv_discrete
from scipy.stats._distn_infrastructure import rv_frozen, rv_sample

# TODO: Add general distributions scipy?
# TODO: Renaming to RandomVariable? Assuming that everything is discrete
# TODO: Add correlated RV.


class DiscreteRV:
    """
    Base class for discrete random variables with seeded RNG support.

    Attributes
    ----------
    distribution : rv_discrete
        A discrete random variable distribution from scipy.stats.
    rng : np.random.Generator
        A dedicated random number generator for reproducibility.
    """

    def __init__(self, distribution: rv_discrete, seed: int = 0) -> None:
        """
        Initializes the discrete random variable.

        Parameters
        ----------
        distribution : rv_discrete
            The discrete distribution (e.g., poisson, binomial).
        seed : int, optional
            The seed for the random number generator. Defaults to 0.
        """
        self.distribution = distribution
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def __eq__(self, other) -> bool:
        """
        Determine whether two DiscreteRV instances are equal.

        Two DiscreteRV instances are considered equal if:
        1. Their underlying probability distributions are the same
           (checked via ``DiscreteRV.same_distribution``).
        2. They were initialized with the same random seed.
        3. Their random number generators are in the same internal state.

        Parameters
        ----------
        other : object
            The object to compare against. Must be an instance of
            ``DiscreteRV`` to be considered for equality.

        Returns
        -------
        bool
            True if both objects represent the same random variable,
            False otherwise.

        Notes
        -----
        - Distribution equality is checked structurally (type, parameters,
          support), not by object identity.
        - RNG state equality ensures reproducibility: two DiscreteRV instances
          that have generated different numbers will not be equal, even if
          their distributions and seeds match.
        """
        if not isinstance(other, DiscreteRV):
            return False
        dist1, dist2 = self.distribution, other.distribution
        dist_eq = DiscreteRV.same_distribution(dist1, dist2)
        seed_eq = self.seed == other.seed
        rng_eq = self.rng.bit_generator.state == other.rng.bit_generator.state
        return dist_eq and seed_eq and rng_eq

    @staticmethod
    def same_distribution(rv1: rv_discrete, rv2: rv_discrete) -> bool:
        """
        Compare two scipy.stats distributions for equality.

        TODO: Perhaps there is a cleaner way for this method, if this method
            is needed at all. It is now only used in __eq__() which is used
            in turn in tests. So perhaps it can be removed.

        Parameters
        ----------
        rv1, rv2 : rv_discrete
            The two distributions to compare.

        Returns
        -------
        bool
            True if both are the same distribution (same type + parameters).
        """

        # Case 1: both are frozen scipy distributions
        if isinstance(rv1, rv_frozen) and isinstance(rv2, rv_frozen):
            return (
                rv1.dist.name == rv2.dist.name
                and rv1.args == rv2.args
                and rv1.kwds == rv2.kwds
            )

        # Case 2: both are rv_sample (from rv_discrete(values=(xk, pk)))
        if isinstance(rv1, rv_sample) and isinstance(rv2, rv_sample):
            return (
                rv1.name == rv2.name
                and np.array_equal(rv1.xk, rv2.xk)
                and np.allclose(rv1.pk, rv2.pk)  # allow float tolerance
            )

        return False

    def copy(self) -> "DiscreteRV":
        """
        Creates a (deep)copy of the object.

        Returns
        -------
        DiscreteRV
            A copy of the random variable.
        """
        return DiscreteRV(self.distribution, self.seed)

    def rvs(self, size: int = 1) -> np.ndarray:
        """
        Generates random samples from the distribution.

        Parameters
        ----------
        size : int, optional
            Number of random samples to generate (default is 1).

        Returns
        -------
        np.ndarray
            Array of random samples.
        """
        return self.distribution.rvs(size=size, random_state=self.rng)

    def mean(self) -> float:
        """
        Returns the mean of the distribution.

        Returns
        -------
        float
            The mean of the distribution.
        """
        return self.distribution.mean()

    def var(self) -> float:
        """
        Returns the variance of the distribution.

        Returns
        -------
        float
            The variance of the distribution.
        """
        return self.distribution.var()

    def ppf(self, p: float) -> int:
        """
        Returns the p-quantile of the distribution (percent-point function).

        Parameters
        ----------
        p : float
            Probability for which the quantile is computed (0 <= p <= 1).

        Returns
        -------
        int
            The smallest integer k such that P(X <= k) >= p.
        """
        return int(self.distribution.ppf(p))

    def reset_rng(self):
        """
        Resets the random number generator (RNG) to the initial seed.
        """
        self.rng = np.random.default_rng(self.seed)


class SeededPoisson(DiscreteRV):
    """
    A seeded Poisson random variable.
    """

    def __init__(self, lam: float, loc: int = 0, seed: int = 0) -> None:
        """
        Initializes the Poisson random variable.

        Parameters
        ----------
        lam : float
            The lambda (rate parameter) of the Poisson distribution.
        loc : int
            The location parameter of the Poisson distribution.
        seed : int, optional
            The seed for the random number generator. Defaults to 0.
        """
        super().__init__(poisson(mu=lam, loc=loc), seed)


class Constant(DiscreteRV):
    """
    A constant random variable that always returns the same value.
    TODO: rv.ppf(0) gives constant minus 1! So not always the same. Idea:
      overwrite the DiscreteRV methods? Alternatively, we can allow that
      constant/ints a re set in PyJobShop and just leave them alone. In the
      set methods, we should only consider the distribution methods. Or perhaps
      even cleaner: when adding a random entity -> make a distinction between
      what is random and what is not.

    Attributes
    ----------
    value : int
        The constant value returned by the random variable.
    """

    def __init__(self, value: int, seed: int = 0) -> None:
        """
        Initializes the Constant random variable.

        Parameters
        ----------
        value : int
            The constant value to be returned by the random variable.
        seed : int, optional
            The seed for the random number generator. Not used in this case.
        """
        # Create a custom discrete distribution with the constant value
        xk = [value]  # The value the generator will always return
        pk = [1]  # Probability of returning the constant value (100%)

        # Call the parent class constructor with this custom distribution
        super().__init__(rv_discrete(name="constant", values=(xk, pk)), seed)


class CustomRV(DiscreteRV):
    """
    A custom discrete random variable with specified values and probabilities.
    """

    def __init__(
        self, values: list[int], probs: list[float], seed: int = 0
    ) -> None:
        """
        Initializes the custom random variable.

        Parameters
        ----------
        values : list[int]
            Possible values the random variable can take.
        probs : list[float]
            Probabilities for each value (>=0 and must sum to 1).
        seed : int, optional
            Seed for the random number generator.
        """
        dist = rv_discrete(name="custom_rv", values=(values, probs))
        super().__init__(dist, seed)
