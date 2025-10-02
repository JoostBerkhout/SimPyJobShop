from scipy.stats import poisson

from pyjobshop import Job, Task
from simpyjobshop import SeededPoisson
from simpyjobshop.RandomEntity import RandomEntity


def get_attr1(entity) -> int:
    if isinstance(entity, dict):
        return entity[0, 1]
    else:
        return entity.attr1


def get_attr2(entity) -> int:
    if isinstance(entity, dict):
        return entity[2, 3]
    else:
        return entity.attr2


def get_attr_dists(entity) -> dict:
    if isinstance(entity, dict):
        return {
            (0, 1): SeededPoisson(lam=5, seed=42),
            (2, 3): SeededPoisson(lam=10, seed=42),
        }
    else:
        return {
            "attr1": SeededPoisson(lam=5, seed=42),
            "attr2": SeededPoisson(lam=10, seed=42),
        }


def copy_distributions(distributions, entity):
    if isinstance(entity, dict):
        keys = [(0, 1), (2, 3)]
    else:
        keys = ["attr1", "attr2"]
    copy_dist1, copy_dist2 = (distributions[k].copy() for k in keys)
    return copy_dist1, copy_dist2


def test_random_entity_methods_for_all():
    """Tests for RandomEntity class methods."""

    job = Job()
    job.attr1 = 1
    job.attr2 = 2

    task = Task()
    task.attr1 = 1
    task.attr2 = 2

    setup_times = {
        (0, 1): 1,
        (2, 3): 2,
    }

    for entity in [job, task, setup_times]:
        distributions = get_attr_dists(entity)
        rand_entity = RandomEntity(entity, distributions)

        assert get_attr1(entity) == 1
        assert get_attr2(entity) == 2

        rand_entity.set_mean_values()
        assert get_attr1(entity) == 5
        assert get_attr2(entity) == 10

        rand_entity.set_percentiles(0.9)
        assert get_attr1(entity) == poisson(5).ppf(0.9)
        assert get_attr2(entity) == poisson(10).ppf(0.9)

        copy_dist1, copy_dist2 = copy_distributions(distributions, entity)
        samples1 = copy_dist1.rvs(size=5)
        samples2 = copy_dist2.rvs(size=5)
        for i in range(5):
            rand_entity.set_random_values()
            assert get_attr1(entity) == samples1[i]
            assert get_attr2(entity) == samples2[i]

        rand_entity.reset_rngs()
        for i in range(5):
            rand_entity.set_random_values()
            assert get_attr1(entity) == samples1[i]
            assert get_attr2(entity) == samples2[i]
