from pyjobshop import MAX_VALUE, Job, Machine, Mode, Renewable, SetupTime, Task
from simpyjobshop.DiscreteRV import CustomRV
from simpyjobshop.RandomModel import RandomModel


def simple_random_model_with_job():
    """
    Simple model with 1 job with random parameters.
    """

    rand_model = RandomModel()
    job_params = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_params)
    }
    job = rand_model.add_job(**dists, name="job")
    return rand_model, job


def test_add_job_parameters():
    """
    Tests that adding a job to the rand_model correctly sets the parameters.
    """

    rand_model, job = simple_random_model_with_job()

    # Check that the job parameters are initialized to their mean values
    assert job.weight == 1
    assert job.release_date == 2
    assert job.due_date == 3
    assert job.deadline == 4

    # Check that the distributions are correctly stored in the RandomJob
    job_params = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_params)
    }
    param_rvs_job = rand_model._random_params.get_params_rvs(job)
    assert param_rvs_job == dists


def test_set_1_quantile():
    """
    Test set_quantile_data(1) for simple_random_model_with_job().
    """
    rand_model, job = simple_random_model_with_job()
    rand_model.set_quantile_data(1)

    # Check that the job parameters are correctly set
    assert job.weight == 2
    assert job.release_date == 3
    assert job.due_date == 4
    assert job.deadline == 5


def test_set_small_quantile():
    """
    Test set_quantile_data(p) with p small for simple_random_model_with_job().
    """
    rand_model, job = simple_random_model_with_job()
    rand_model.set_quantile_data(0)  # sets parameters to their min values - 1

    # Check that the job parameters are correctly set
    assert job.weight == -1
    assert job.release_date == 0
    assert job.due_date == 1
    assert job.deadline == 2

    # Check that the job parameters are correctly set for p=0.01
    rand_model.set_quantile_data(0.01)  # sets parameters to their min values
    assert job.weight == 0
    assert job.release_date == 1
    assert job.due_date == 2
    assert job.deadline == 3


def test_set_mean():
    """
    Test set_mean() for simple_random_model_with_job().
    """
    rand_model, job = simple_random_model_with_job()
    rand_model.set_random_data()  # set default means to some random data
    rand_model.set_mean_data()

    # Check that the job parameters are correctly set
    assert job.weight == 1
    assert job.release_date == 2
    assert job.due_date == 3
    assert job.deadline == 4


def test_set_random_data():
    """
    Tests solve() with random data multiple times.
    """

    # Determine expected samples for job parameters
    job_params = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_params)
    }
    expected_samples = {name: rv.rvs(5) for name, rv in dists.items()}

    rand_model, job = simple_random_model_with_job()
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
    job_params = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_params)
    }

    rand_model, job = simple_random_model_with_job()
    param_rvs_job = rand_model._random_params.get_params_rvs(job)
    assert param_rvs_job == dists

    rand_model.set_random_data()
    assert param_rvs_job != dists

    rand_model.reset_rngs()
    assert param_rvs_job == dists


# TODO: Also add the above test for other entities that can be random.


def create_random_model_with_all_entities():
    """
    Creates a RandomModel with all entities and constraints.

    TODO: Make sure all entities have random params (if allowed).
    """
    rand_model = RandomModel()

    # Add a random job with random parameters
    job_params = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_params)
    }
    job = rand_model.add_job(**dists, name="job")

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


def test_random_machines():
    """
    Tests machines with random breaks.
    TODO: This is for some first testing of random machines. Should be
        generalized and expanded.
    """
    rand_model, job, machine1, machine2, task1, task2 = (
        create_random_model_with_all_entities()
    )

    # Add a random machine with random breaks
    rvs_breaks = [
        (CustomRV([0, 2], [0.5, 0.5]), 2),
        (3, CustomRV([3, 5], [0.5, 0.5])),
    ]
    machine = rand_model.add_machine(breaks=rvs_breaks)

    # Check whether it is initialized to mean values
    assert machine.breaks == [(1, 2), (3, 4)]

    # Check quantile data setting
    rand_model.set_quantile_data(1)
    assert machine.breaks == [(2, 2), (3, 5)]

    rand_model.set_quantile_data(0)
    assert machine.breaks == [(-1, 2), (3, 2)]

    rand_model.set_quantile_data(0.01)
    assert machine.breaks == [(0, 2), (3, 3)]

    # Check random samples
    same_rvs_breaks = [
        (CustomRV([0, 2], [0.5, 0.5]), CustomRV([3, 5], [0.5, 0.5]))
    ]
    expected_samples = zip(
        same_rvs_breaks[0][0].rvs(5),
        same_rvs_breaks[0][1].rvs(5),
        strict=False,
    )
    for start_sample, end_sample in expected_samples:
        rand_model.set_random_data()
        assert machine.breaks == [(start_sample, 2), (3, end_sample)]


def test_random_mode():
    """
    Tests machines with random mode.
    TODO: This is for some first testing of random mode. Should be
        generalized and expanded.
    """
    rand_model, job, machine1, machine2, task1, task2 = (
        create_random_model_with_all_entities()
    )

    # Add a random machine with random breaks
    rvs_demands = [
        CustomRV([0, 2], [0.5, 0.5]),
        2,
        CustomRV([2, 4], [0.5, 0.5]),
    ]
    machine3 = rand_model.add_machine()
    mode = rand_model.add_mode(
        task=task1,
        resources=[machine1, machine2, machine3],
        duration=1,
        demands=rvs_demands,
    )

    # Check whether it is initialized to mean values
    assert mode.demands == [1, 2, 3]

    # Check quantile data setting
    rand_model.set_quantile_data(1)
    assert mode.demands == [2, 2, 4]

    rand_model.set_quantile_data(0)
    assert mode.demands == [-1, 2, 1]

    rand_model.set_quantile_data(0.01)
    assert mode.demands == [0, 2, 2]

    # Check random samples
    same_rvs_demands = [
        (CustomRV([0, 2], [0.5, 0.5]), CustomRV([2, 4], [0.5, 0.5]))
    ]
    expected_samples = zip(
        same_rvs_demands[0][0].rvs(5),
        same_rvs_demands[0][1].rvs(5),
        strict=False,
    )
    for demand_sample1, demand_sample2 in expected_samples:
        rand_model.set_random_data()
        assert mode.demands == [demand_sample1, 2, demand_sample2]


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

    # Test different RNG states
    rand_model2.reset_rngs()
    assert rand_model1 != rand_model2
    rand_model1.reset_rngs()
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

    # Reset RNGs in the copy, they should not be equal anymore
    copy_rand_model.reset_rngs()
    assert rand_model != copy_rand_model
    rand_model.reset_rngs()
    assert rand_model == copy_rand_model


class TestFlattenIterablesInKwargs:
    """
    Tests for RandomParams._flatten_iterables_in_kwargs.
    """

    def test_simple_list(self):
        """
        Flattens a single-level list correctly.
        """
        kwargs = {"x": [1, 2, 3]}
        result = RandomModel._flatten_iterables_in_kwargs(kwargs)
        assert result == {"x[0]": 1, "x[1]": 2, "x[2]": 3}

    def test_nested_list(self):
        """
        Flattens a nested list structure correctly.
        """
        kwargs = {"x": [[1, 2], [3, 4]]}
        result = RandomModel._flatten_iterables_in_kwargs(kwargs)
        assert result == {
            "x[0][0]": 1,
            "x[0][1]": 2,
            "x[1][0]": 3,
            "x[1][1]": 4,
        }

    def test_mixed_types(self):
        """
        Handles mixed iterables and scalar values.
        """
        kwargs = {"a": [1, "hello", [2, 3]], "b": 999}
        result = RandomModel._flatten_iterables_in_kwargs(kwargs)
        assert result == {
            "a[0]": 1,
            "a[1]": "hello",
            "a[2][0]": 2,
            "a[2][1]": 3,
            "b": 999,
        }

    def test_treat_strings_as_atomic(self):
        """
        Treats strings as atomic (not iterable).
        """
        kwargs = {"x": ["abc", "def"], "y": "xyz"}
        result = RandomModel._flatten_iterables_in_kwargs(kwargs)
        assert result == {"x[0]": "abc", "x[1]": "def", "y": "xyz"}

    def test_empty_iterables(self):
        """
        Flattened values are references, not copies.
        """
        kwargs = {
            "empty_list": [],
            "empty_nested": [[]],
            "empty_nested_multiple": [[], []],
        }
        result = RandomModel._flatten_iterables_in_kwargs(kwargs)
        assert result == {}

        kwargs = {"non_empty_with_empty_list": [[1, []]]}
        result = RandomModel._flatten_iterables_in_kwargs(kwargs)
        assert result == {"non_empty_with_empty_list[0][0]": 1}

    def test_values_are_references(self):
        """
        Flattened values are references, not copies.
        """
        a = [CustomRV([0, 1], [0.5, 0.5])]
        kwargs = {"x": [a]}
        result = RandomModel._flatten_iterables_in_kwargs(kwargs)

        # The flattened value should refer to the original object
        assert result["x[0][0]"] is a[0]

    def test_deeply_nested_list(self):
        """
        Flattens deeply nested lists of arbitrary depth.
        """
        kwargs = {"x": [[[1], [2]], [[3], [4]]]}
        result = RandomModel._flatten_iterables_in_kwargs(kwargs)
        assert result == {
            "x[0][0][0]": 1,
            "x[0][1][0]": 2,
            "x[1][0][0]": 3,
            "x[1][1][0]": 4,
        }


class TestReplaceRVsWithMeans:
    """
    Tests for RandomModel._replace_rvs_with_means.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rv1 = CustomRV([0, 2], [0.5, 0.5])
        self.rv2 = CustomRV([0, 4], [0.5, 0.5])

    def test_single_discrete_rv(self):
        """
        Test that a single DiscreteRV is replaced by its integer mean value.
        """
        result = RandomModel._replace_rvs_with_means(self.rv1)
        assert result == 1
        assert isinstance(result, int)

    def test_dict_with_rvs(self):
        """
        Test that a dict containing DiscreteRV instances is replaced correctly,
        returning a new dict with integer means.
        """
        data = {"a": self.rv1, "b": 3}
        result = RandomModel._replace_rvs_with_means(data)
        assert result == {"a": 1, "b": 3}
        assert result is not data  # new dict
        assert result["b"] is data["b"]  # unchanged reference for non-RV

    def test_list_with_nested_rvs(self):
        """
        Test that a list with nested structures correctly replaces all
        DiscreteRV instances with their integer mean values.
        """
        data = [1, [self.rv1, 3], self.rv2]
        result = RandomModel._replace_rvs_with_means(data)
        assert result == [1, [1, 3], 2]
        assert result is not data
        assert isinstance(result[1], list)

    def test_tuple_with_rvs(self):
        """
        Test that tuples are correctly handled and replaced with new tuples
        containing integer mean values.
        """
        data = (self.rv1, 7)
        result = RandomModel._replace_rvs_with_means(data)
        assert result == (1, 7)
        assert isinstance(result, tuple)
        assert result is not data

    def test_nested_dicts_and_tuples(self):
        """
        Test that deeply nested dicts and tuples are traversed recursively,
        replacing all DiscreteRV instances with integer mean values.
        """
        data = {"outer": {"inner": (self.rv1, [self.rv2, "x"])}}
        result = RandomModel._replace_rvs_with_means(data)
        expected = {"outer": {"inner": (1, [2, "x"])}}
        assert result == expected
        assert result is not data
        assert result["outer"] is not data["outer"]

    def test_non_container_object_unchanged(self):
        """
        Test that non-container, non-DiscreteRV objects are returned unchanged.
        """
        obj = 42
        result = RandomModel._replace_rvs_with_means(obj)
        assert result is obj


class TestSetFlattenKwargs:
    """
    Tests for RandomModel._set_flatten_kwargs.
    """

    def test_set_simple_value(self):
        """
        Test setting a simple (non-indexed) value in kwargs.
        """
        kwargs = {"x": 1, "y": 2}
        flatten_kwargs = {"x": 10}
        RandomModel._set_flatten_kwargs(kwargs, flatten_kwargs)
        assert kwargs == {"x": 10, "y": 2}

    def test_set_single_index(self):
        """
        Test setting a value at a single index level.
        """
        kwargs = {"x": [1, 2, 3]}
        flatten_kwargs = {"x[1]": 99}
        RandomModel._set_flatten_kwargs(kwargs, flatten_kwargs)
        assert kwargs == {"x": [1, 99, 3]}

    def test_set_nested_indices(self):
        """
        Test setting a value at multiple nested index levels.
        """
        kwargs = {"x": [[1, 2], [3, 4]]}
        flatten_kwargs = {"x[0][1]": 99, "x[1][0]": 88}
        RandomModel._set_flatten_kwargs(kwargs, flatten_kwargs)
        assert kwargs == {"x": [[1, 99], [88, 4]]}

    def test_set_deeply_nested_indices(self):
        """
        Test setting values in deeply nested structures.
        """
        kwargs = {"data": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]}
        flatten_kwargs = {
            "data[0][0][0]": 100,
            "data[0][1][1]": 200,
            "data[1][0][0]": 300,
            "data[1][1][1]": 400,
        }
        RandomModel._set_flatten_kwargs(kwargs, flatten_kwargs)
        assert kwargs == {"data": [[[100, 2], [3, 200]], [[300, 6], [7, 400]]]}

    def test_set_mixed_simple_and_indexed(self):
        """
        Test setting both simple and indexed keys in the same call.
        """
        kwargs = {"x": [1, 2, 3], "y": 10}
        flatten_kwargs = {"x[1]": 99, "y": 100}
        RandomModel._set_flatten_kwargs(kwargs, flatten_kwargs)
        assert kwargs == {"x": [1, 99, 3], "y": 100}

    def test_set_with_custom_rv_objects(self):
        """
        Test setting DiscreteRV objects in nested structures.
        """
        rv1 = CustomRV([0, 2], [0.5, 0.5])
        rv2 = CustomRV([1, 3], [0.5, 0.5])
        kwargs = {"x": [None, None]}
        flatten_kwargs = {"x[0]": rv1, "x[1]": rv2}
        RandomModel._set_flatten_kwargs(kwargs, flatten_kwargs)
        assert kwargs["x"][0] is rv1
        assert kwargs["x"][1] is rv2

    def test_set_empty_flatten_kwargs(self):
        """
        Test that empty flatten_kwargs doesn't change anything.
        """
        kwargs = {"x": [1, 2, 3], "y": 5}
        original_kwargs = kwargs.copy()
        flatten_kwargs = {}
        RandomModel._set_flatten_kwargs(kwargs, flatten_kwargs)
        assert kwargs == original_kwargs

    def test_set_with_breaks_structure(self):
        """
        Test setting values in a structure similar to machine breaks.
        """
        kwargs = {"breaks": [(1, 2), (3, 4), (5, 6)]}
        flatten_kwargs = {
            "breaks[0]": (10, 20),
            "breaks[2]": (50, 60),
        }
        RandomModel._set_flatten_kwargs(kwargs, flatten_kwargs)
        assert kwargs == {"breaks": [(10, 20), (3, 4), (50, 60)]}


class TestFindRVsInKwargs:
    """
    Tests for RandomModel._find_rvs_in_kwargs static method.

    TODO: Perhaps a bit overkill for such a simple method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rv1 = CustomRV([0, 2], [0.5, 0.5])
        self.rv2 = CustomRV([0, 4], [0.5, 0.5])

    def test_empty_kwargs(self):
        """
        Test that an empty kwargs dict returns an empty dict.
        """
        result = RandomModel._find_rvs_in_kwargs({})
        assert result == {}

    def test_no_rvs(self):
        """
        Test that a dict with no DiscreteRV values returns empty dict.
        """
        kwargs = {"a": 1, "b": "string", "c": 3.14}
        result = RandomModel._find_rvs_in_kwargs(kwargs)
        assert result == {}

    def test_some_rvs(self):
        """
        Test that only DiscreteRV instances are returned in the result.
        """
        kwargs = {"weight": self.rv1, "deadline": 10, "release_date": self.rv2}
        result = RandomModel._find_rvs_in_kwargs(kwargs)
        expected = {"weight": self.rv1, "release_date": self.rv2}
        assert result == expected

    def test_all_rvs(self):
        """
        Test that all items are returned if all values are DiscreteRV.
        """
        kwargs = {"x": self.rv1, "y": self.rv2}
        result = RandomModel._find_rvs_in_kwargs(kwargs)
        expected = {"x": self.rv1, "y": self.rv2}
        assert result == expected


class TestWithMeansAndStoreRvsDecorator:
    """
    Tests for the _with_means_and_store_rvs decorator.
    """

    def test_replaces_rv_with_mean(self):
        """
        Test that the decorator replaces DiscreteRVs with their means.
        """
        rand_model = RandomModel()
        rv_weight = CustomRV([0, 2], [0.5, 0.5])

        job = rand_model.add_job(weight=rv_weight)

        # The job should have the mean value
        assert job.weight == 1
        # The RV should be stored
        stored_rvs = rand_model._random_params.get_params_rvs(job)
        assert "weight" in stored_rvs
        assert stored_rvs["weight"] == rv_weight

    def test_with_positional_args(self):
        """
        Test that the decorator works with positional arguments.
        """
        rand_model = RandomModel()
        rv_weight = CustomRV([2, 4], [0.5, 0.5])
        rv_release = CustomRV([1, 3], [0.5, 0.5])

        # Pass as positional args (weight, release_date)
        job = rand_model.add_job(rv_weight, rv_release)

        assert job.weight == 3
        assert job.release_date == 2
        stored_rvs = rand_model._random_params.get_params_rvs(job)
        assert stored_rvs["weight"] == rv_weight
        assert stored_rvs["release_date"] == rv_release

    def test_with_mixed_args_kwargs(self):
        """
        Test that the decorator works with mixed positional and keyword args.
        """
        rand_model = RandomModel()
        rv_weight = CustomRV([0, 2], [0.5, 0.5])
        rv_deadline = CustomRV([10, 12], [0.5, 0.5])

        # Mix positional and keyword args
        job = rand_model.add_job(rv_weight, deadline=rv_deadline)

        assert job.weight == 1
        assert job.deadline == 11
        stored_rvs = rand_model._random_params.get_params_rvs(job)
        assert stored_rvs["weight"] == rv_weight
        assert stored_rvs["deadline"] == rv_deadline

    def test_preserves_non_rv_params(self):
        """
        Test that non-DiscreteRV parameters are passed through unchanged.
        """
        rand_model = RandomModel()
        rv_weight = CustomRV([0, 2], [0.5, 0.5])

        job = rand_model.add_job(
            weight=rv_weight,
            release_date=5,  # non-RV
            deadline=100,  # non-RV
            name="test_job",  # non-RV
        )

        assert job.weight == 1  # from RV mean
        assert job.release_date == 5  # unchanged
        assert job.deadline == 100  # unchanged
        assert job.name == "test_job"  # unchanged

        # Only the RV should be stored
        stored_rvs = rand_model._random_params.get_params_rvs(job)
        assert len(stored_rvs) == 1
        assert "weight" in stored_rvs

    def test_with_nested_rvs_in_list(self):
        """
        Test that the decorator handles nested DiscreteRVs in lists.
        """
        rand_model = RandomModel()
        job = rand_model.add_job()
        task = rand_model.add_task(job=job)

        rv1 = CustomRV([0, 2], [0.5, 0.5])
        rv2 = CustomRV([4, 6], [0.5, 0.5])

        mode = rand_model.add_mode(
            task=task,
            resources=[rand_model.add_machine() for _ in range(3)],
            duration=10,
            demands=[rv1, 5, rv2],
        )

        # Check means are used
        assert mode.demands == [1, 5, 5]

        # Check RVs are stored with flattened keys
        stored_rvs = rand_model._random_params.get_params_rvs(mode)
        assert "demands[0]" in stored_rvs
        assert "demands[2]" in stored_rvs
        assert stored_rvs["demands[0]"] == rv1
        assert stored_rvs["demands[2]"] == rv2

    def test_with_nested_rvs_in_tuples(self):
        """
        Test that the decorator handles nested DiscreteRVs in list of tuples.
        """
        rand_model = RandomModel()

        rv_start = CustomRV([0, 2], [0.5, 0.5])
        rv_end = CustomRV([20, 22], [0.5, 0.5])

        machine = rand_model.add_machine(breaks=[(rv_start, 5), (20, rv_end)])

        # Check means are used
        assert machine.breaks == [(1, 5), (20, 21)]

        # Check RVs are stored with flattened keys
        stored_rvs = rand_model._random_params.get_params_rvs(machine)
        assert "breaks[0][0]" in stored_rvs
        assert "breaks[1][1]" in stored_rvs
        assert stored_rvs["breaks[0][0]"] == rv_start
        assert stored_rvs["breaks[1][1]"] == rv_end

    def test_with_multiple_methods(self):
        """
        Test that the decorator works correctly across different methods.
        """
        rand_model = RandomModel()

        rv_weight = CustomRV([0, 2], [0.5, 0.5])
        rv_duration = CustomRV([5, 7], [0.5, 0.5])
        rv_delay = CustomRV([1, 3], [0.5, 0.5])

        job = rand_model.add_job(weight=rv_weight)
        task1 = rand_model.add_task(job=job)
        task2 = rand_model.add_task(job=job)
        machine = rand_model.add_machine()
        mode = rand_model.add_mode(task1, machine, rv_duration)
        constraint = rand_model.add_start_before_start(task1, task2, rv_delay)

        # Check all entities have their RVs stored
        params_rvs = rand_model._random_params.get_params_rvs
        assert params_rvs(job)["weight"] == rv_weight
        assert params_rvs(mode)["duration"] == rv_duration
        assert params_rvs(constraint)["delay"] == rv_delay

    def test_returns_correct_type(self):
        """
        Test that the decorated method returns the correct type.
        """
        rand_model = RandomModel()

        job = rand_model.add_job()
        assert isinstance(job, Job)

        task = rand_model.add_task()
        assert isinstance(task, Task)

        machine = rand_model.add_machine()
        assert isinstance(machine, Machine)

        mode = rand_model.add_mode(task, machine, 10)
        assert isinstance(mode, Mode)

        renewable = rand_model.add_renewable(10)
        assert isinstance(renewable, Renewable)

        setup = rand_model.add_setup_time(machine, task, task, 5)
        assert isinstance(setup, SetupTime)

    def test_with_default_values(self):
        """
        Test that the decorator respects default parameter values.
        """
        rand_model = RandomModel()

        # add_job has default values for weight, release_date, deadline
        job = rand_model.add_job()

        assert job.weight == 1
        assert job.release_date == 0
        assert job.deadline == MAX_VALUE

        # No RVs should be stored since we used defaults
        stored_rvs = rand_model._random_params.get_params_rvs(job)
        assert len(stored_rvs) == 0

    def test_with_all_rv_params(self):
        """
        Test decorator when all eligible parameters are DiscreteRVs.

        TODO: Overlap with tests before. Restructure tests.
        """
        rand_model = RandomModel()

        job_rvs = {
            "weight": CustomRV([0, 2], [0.5, 0.5]),
            "release_date": CustomRV([1, 3], [0.5, 0.5]),
            "deadline": CustomRV([10, 12], [0.5, 0.5]),
            "due_date": CustomRV([8, 10], [0.5, 0.5]),
        }

        job = rand_model.add_job(**job_rvs)

        # All should use means
        assert job.weight == 1
        assert job.release_date == 2
        assert job.deadline == 11
        assert job.due_date == 9

        # All RVs should be stored
        stored_rvs = rand_model._random_params.get_params_rvs(job)
        assert len(stored_rvs) == 4
        for key, rv in job_rvs.items():
            assert stored_rvs[key] == rv


class TestMapArgsToKwargs:
    """
    Tests for RandomModel._map_args_to_kwargs static method.
    """

    def test_positional_args_only(self):
        """
        Test mapping only positional arguments to parameter names.
        """

        def example_func(a, b, c):
            pass

        result = RandomModel._map_args_to_kwargs(example_func, 1, 2, 3)
        assert result == {"a": 1, "b": 2, "c": 3}

    def test_keyword_args_only(self):
        """
        Test mapping only keyword arguments.
        """

        def example_func(a, b, c):
            pass

        result = RandomModel._map_args_to_kwargs(example_func, a=1, b=2, c=3)
        assert result == {"a": 1, "b": 2, "c": 3}

    def test_mixed_args_and_kwargs(self):
        """
        Test mapping mixed positional and keyword arguments.
        """

        def example_func(a, b, c, d):
            pass

        result = RandomModel._map_args_to_kwargs(example_func, 1, 2, c=3, d=4)
        assert result == {"a": 1, "b": 2, "c": 3, "d": 4}

    def test_with_defaults(self):
        """
        Test that default values are applied when not provided.
        """

        def example_func(a, b=10, c=20):
            pass

        result = RandomModel._map_args_to_kwargs(example_func, 1)
        assert result == {"a": 1, "b": 10, "c": 20}

    def test_override_defaults(self):
        """
        Test that provided arguments override default values.
        """

        def example_func(a, b=10, c=20):
            pass

        result = RandomModel._map_args_to_kwargs(example_func, 1, 5, c=30)
        assert result == {"a": 1, "b": 5, "c": 30}

    def test_no_arguments(self):
        """
        Test function with no arguments.
        """

        def example_func():
            pass

        result = RandomModel._map_args_to_kwargs(example_func)
        assert result == {}
