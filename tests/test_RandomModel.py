from simpyjobshop.DiscreteRV import CustomRV
from simpyjobshop.RandomModel import RandomModel


def simple_random_model_with_job():
    """
    Simple model with 1 job with random attributes.
    """

    rand_model = RandomModel()
    job_attrs = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_attrs)
    }
    rand_job = rand_model.add_job(**dists, name="job")
    return rand_model, rand_job


def test_add_job_attributes():
    """
    Tests that adding a job to the rand_model correctly sets the attributes.
    """

    rand_model, rand_job = simple_random_model_with_job()
    job = rand_job.entity

    # Check that the job attributes are initialized to their mean values
    assert job.weight == 1
    assert job.release_date == 2
    assert job.due_date == 3
    assert job.deadline == 4

    # Check that the distributions are correctly stored in the RandomJob
    job_attrs = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_attrs)
    }
    assert rand_job.distributions == dists


def test_set_1_quantile():
    """
    Test set_quantile_data(1) for simple_random_model_with_job().
    """
    rand_model, rand_job = simple_random_model_with_job()
    rand_model.set_quantile_data(1)

    # Check that the job attributes are correctly set
    job = rand_job.entity
    assert job.weight == 2
    assert job.release_date == 3
    assert job.due_date == 4
    assert job.deadline == 5


def test_set_small_quantile():
    """
    Test set_quantile_data(p) with p small for simple_random_model_with_job().
    """
    rand_model, rand_job = simple_random_model_with_job()
    rand_model.set_quantile_data(0)  # sets attributes to their min values - 1

    # Check that the job attributes are correctly set
    job = rand_job.entity
    assert job.weight == -1
    assert job.release_date == 0
    assert job.due_date == 1
    assert job.deadline == 2

    # Check that the job attributes are correctly set for p=0.01
    rand_model.set_quantile_data(0.01)  # sets attributes to their min values
    assert job.weight == 0
    assert job.release_date == 1
    assert job.due_date == 2
    assert job.deadline == 3


def test_set_mean():
    """
    Test set_mean() for simple_random_model_with_job().
    """
    rand_model, rand_job = simple_random_model_with_job()
    rand_model.set_random_data()  # set default means to some random data
    rand_model.set_mean_data()

    # Check that the job attributes are correctly set
    job = rand_job.entity
    assert job.weight == 1
    assert job.release_date == 2
    assert job.due_date == 3
    assert job.deadline == 4


def test_set_random_data():
    """
    Tests solve() with random data multiple times.
    """

    # Determine expected samples for job attributes
    job_attrs = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_attrs)
    }
    expected_samples = {name: rv.rvs(5) for name, rv in dists.items()}

    rand_model, rand_job = simple_random_model_with_job()
    job = rand_job.entity
    for idx in range(5):
        rand_model.set_random_data()
        assert job.weight == expected_samples["weight"][idx]
        assert job.release_date == expected_samples["release_date"][idx]
        assert job.due_date == expected_samples["due_date"][idx]
        assert job.deadline == expected_samples["deadline"][idx]


def test_reset_rngs():
    """
    Tests reset_rngs() for simple_random_model_with_job().
    """

    # Set independent distributions for testing
    job_attrs = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_attrs)
    }

    rand_model, rand_job = simple_random_model_with_job()
    assert rand_job.distributions == dists

    rand_model.set_random_data()
    assert rand_job.distributions != dists

    rand_model.reset_rngs()
    assert rand_job.distributions == dists


# TODO: Also add the above test for other entities that can be random.

split_params = RandomModel.split_params


def test_split_params_args():
    """
    Tests split_params with a function with only positional arguments.
    """

    def f(a, b, c, d, e):
        pass

    rv1 = CustomRV([0, 1], [0.5, 0.5])
    rv2 = CustomRV([0, 2], [0.5, 0.5])
    job = RandomModel().add_job().entity
    constants, rvs = split_params(f, 5, rv1, job, rv2, "42")

    assert constants == {"a": 5, "c": job, "e": "42"}
    assert rvs == {"b": rv1, "d": rv2}

    # Test with keywords and different order
    constants, rvs = split_params(f, e=5, c=rv1, d=job, b=rv2, a="42")
    assert constants == {"a": "42", "d": job, "e": 5}
    assert rvs == {"c": rv1, "b": rv2}


def test_split_params_args_and_kwargs():
    """
    Tests split_params with a function with positional and keyword arguments.
    """
    dist = CustomRV([0, 1], [0.5, 0.5])

    def f(a, b, c=10, d=dist, e=None):
        pass

    rv = CustomRV([0, 1], [0.5, 0.5])
    constants, rvs = split_params(f, b=rv, a=5)

    assert constants == {"a": 5, "c": 10, "e": None}
    assert rvs == {"b": rv, "d": dist}


def test_split_params_with_empty_function_signature():
    """
    Tests split_params with a function with no parameters.
    """

    def f():
        pass

    constants, rvs = split_params(f)
    assert constants == {}
    assert rvs == {}


def create_random_model_with_all_entities():
    """
    Creates a RandomModel with all entities and constraints.
    """
    rand_model = RandomModel()

    # Add a random job with random attributes
    job_attrs = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_attrs)
    }
    rand_job = rand_model.add_job(**dists, name="job")
    job = rand_job.entity

    # Add non-random entities and constraints
    machine1, machine2 = [rand_model.add_machine() for _ in range(2)]
    task1, task2 = [rand_model.add_task(job=job) for _ in range(2)]

    mode1 = rand_model.add_mode(task1, machine1, 1)
    mode2 = rand_model.add_mode(task2, machine2, 2)

    rand_model.add_start_before_start(task1, task2)
    rand_model.add_start_before_end(task1, task2)
    rand_model.add_end_before_end(task1, task2)
    rand_model.add_end_before_start(task1, task2)
    rand_model.add_identical_resources(task2, task1)
    rand_model.add_different_resources(task2, task1)
    rand_model.add_consecutive(task2, task1)
    rand_model.add_same_sequence(machine1, machine2, [task1], [task2])
    rand_model.add_setup_time(machine1, task1, task2, 3)
    rand_model.add_setup_time(machine2, task1, task2, 4)
    rand_model.add_mode_dependency(mode1, [mode2])
    rand_model.add_select_all_or_none([task1, task2], task1)
    rand_model.add_select_at_least_one([task1, task2])
    rand_model.add_select_exactly_one([task1, task2])

    rand_model.set_objective(weight_total_flow_time=1)

    return rand_model, job, machine1, machine2, task1, task2


def test_eq():
    """
    Tests the equality method of RandomModel.
    """
    rand_model1, job1, machine1_1, machine2_1, task1_1, task2_1 = (
        create_random_model_with_all_entities()
    )
    rand_model2, job2, machine1_2, machine2_2, task1_2, task2_2 = (
        create_random_model_with_all_entities()
    )
    assert rand_model1 == rand_model2

    # Test changing random data
    rand_model2.set_random_data()
    assert rand_model1 != rand_model2
    rand_model1.set_random_data()
    assert rand_model1 == rand_model2

    # Test adding new entities
    rand_model2.add_job()
    assert rand_model1 != rand_model2
    rand_model1.add_job()
    assert rand_model1 == rand_model2

    rand_model2.add_machine()
    assert rand_model1 != rand_model2
    rand_model1.add_machine()
    assert rand_model1 == rand_model2

    rand_model2.add_task(job=job2)
    assert rand_model1 != rand_model2
    rand_model1.add_task(job=job1)
    assert rand_model1 == rand_model2

    rand_model2.add_mode(task1_2, machine2_2, 10)
    assert rand_model1 != rand_model2
    rand_model1.add_mode(task1_1, machine2_1, 10)
    assert rand_model1 == rand_model2

    # Test changing some constraints
    rand_model2.add_start_before_start(task2_2, task1_2)
    assert rand_model1 != rand_model2
    rand_model1.add_start_before_start(task2_1, task1_1)
    assert rand_model1 == rand_model2

    rand_model2.add_end_before_end(task2_2, task1_2)
    assert rand_model1 != rand_model2
    rand_model1.add_end_before_end(task2_1, task1_1)
    assert rand_model1 == rand_model2

    # Test changing objective
    rand_model2.set_objective(weight_total_flow_time=2)
    assert rand_model1 != rand_model2
    rand_model1.set_objective(weight_total_flow_time=2)
    assert rand_model1 == rand_model2


def test_copy():
    """
    Tests the (deep) copy method of RandomModel.
    """
    rand_model, job, machine1, machine2, task1, task2 = (
        create_random_model_with_all_entities()
    )

    # Copy the model
    copy_rand_model = rand_model.copy()
    assert rand_model == copy_rand_model

    # Change the copy, they should not be equal anymore
    copy_rand_model.set_random_data()
    assert rand_model != copy_rand_model

    # But a new copy of the modified copy should be equal
    copy_of_copy_rand_model = copy_rand_model.copy()
    assert copy_rand_model == copy_of_copy_rand_model

    # Change the original similarly, they should be equal again
    rand_model.set_random_data()
    assert rand_model == copy_rand_model

    # Add new entities to the copy, they should not be equal anymore
    copy_rand_model.add_job()
    assert rand_model != copy_rand_model

    # Again, a new copy of the modified copy should be equal
    copy_of_copy_rand_model = copy_rand_model.copy()
    assert copy_rand_model == copy_of_copy_rand_model

    # Add the same entities to the original, they should be equal again
    rand_model.add_job()
    assert rand_model == copy_rand_model
