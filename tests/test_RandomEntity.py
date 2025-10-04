from scipy.stats import poisson

from pyjobshop import Job, SetupTime, Task
from simpyjobshop import SeededPoisson
from simpyjobshop.RandomEntity import RandomEntity


def test_random_entity_methods():
    """Tests for RandomEntity class methods.

    TODO: Perhaps split into separate tests for each method and use parametrize
        for job, task and setup time.
    """

    # Init Job, Task and SetupTime with two dummy attributes
    job = Job()
    job._attr1 = 1
    job._attr2 = 2

    task = Task()
    task._attr1 = 1
    task._attr2 = 2

    setup_time = SetupTime(0, 0, 0, 0)
    setup_time._attr1 = 1
    setup_time._attr2 = 2

    for entity in [job, task, setup_time]:
        distributions = {
            "attr1": SeededPoisson(lam=5, seed=42),
            "attr2": SeededPoisson(lam=10, seed=42),
        }
        rand_entity = RandomEntity(entity, distributions)

        assert entity._attr1 == 1  # type: ignore
        assert entity._attr2 == 2  # type: ignore

        rand_entity.set_mean_values()
        assert entity._attr1 == 5  # type: ignore
        assert entity._attr2 == 10  # type: ignore

        rand_entity.set_percentiles(0.9)
        assert entity._attr1 == poisson(5).ppf(0.9)  # type: ignore
        assert entity._attr2 == poisson(10).ppf(0.9)  # type: ignore

        copy_dist1 = distributions["attr1"].copy()
        copy_dist2 = distributions["attr2"].copy()
        samples1 = copy_dist1.rvs(size=5)
        samples2 = copy_dist2.rvs(size=5)
        for i in range(5):
            rand_entity.set_random_values()
            assert entity._attr1 == samples1[i]  # type: ignore
            assert entity._attr2 == samples2[i]  # type: ignore

        rand_entity.reset_rngs()
        for i in range(5):
            rand_entity.set_random_values()
            assert entity._attr1 == samples1[i]  # type: ignore
            assert entity._attr2 == samples2[i]  # type: ignore
