from collections import defaultdict

import pytest

from pyjobshop import (
    MAX_VALUE,
    EndBeforeEnd,
    EndBeforeStart,
    Job,
    Machine,
    Mode,
    NonRenewable,
    Renewable,
    SetupTime,
    Solution,
    StartBeforeEnd,
    StartBeforeStart,
    Task,
    TaskData,
)
from simpyjobshop.DiscreteRV import Bernoulli, CustomRV
from simpyjobshop.RandomModel import RandomModel
from simpyjobshop.RandomParams import RandomParams
from simpyjobshop.solvers.ortools import SimCPModel
from tests.example_problems import (
    one_machine_optional_task,
    one_machine_with_setup,
    two_machines_with_random_optional_task,
    two_machines_with_setup,
)


class TestCopyForFixedSolution:
    """Tests for RandomModel.copy_for_fixed_solution."""

    # TODO: add test_copy_for_solution() tests in case of random durations
    # TODO: add test_copy_for_solution() tests in case of project scheduling?

    def test_copy_for_solution_one_machine(self):
        """Fixes a solution for a single-machine problem."""
        rand_model = one_machine_with_setup()

        # Create worst solution task2 -> task1 (with setup time)
        task1 = TaskData(mode=0, resources=[0], start=12, end=13)
        task2 = TaskData(mode=1, resources=[0], start=0, end=2)
        solution = Solution(tasks=[task1, task2])

        # Solve copy_for_fixed_solution()'s model
        new_rand_model = rand_model.copy_for_fixed_solution(solution)
        result2 = new_rand_model.solve(display=False)
        assert result2.status.value == "Optimal"
        assert result2.objective == 13
        assert result2.best.tasks[0] == task1
        assert result2.best.tasks[1] == task2

    def test_copy_for_solution_two_machine(self):
        """Fixes a solution for a two-machine problem."""
        rand_model = two_machines_with_setup()

        # Create worst solution task2 -> task1 (with setup time)
        task1 = TaskData(mode=1, resources=[1], start=30, end=40)
        task2 = TaskData(mode=3, resources=[1], start=0, end=20)
        solution = Solution(tasks=[task1, task2])

        # Solve copy_for_fixed_solution()'s model
        new_rand_model = rand_model.copy_for_fixed_solution(solution)
        result2 = new_rand_model.solve(display=False)
        task1.mode = 0  # Manually adjust mode indices
        task2.mode = 1
        assert result2.status.value == "Optimal"
        assert result2.objective == 40
        assert result2.best.tasks[0] == task1
        assert result2.best.tasks[1] == task2

    def test_copy_for_solution_optional_task_present(self):
        """Handles an optional task that is present in the solution."""
        rand_model = one_machine_optional_task()

        # Create solution with both task present in order task2 -> task1
        task1 = TaskData(mode=0, resources=[0], start=2, end=3)
        task2 = TaskData(mode=1, resources=[0], start=0, end=2)
        solution = Solution(tasks=[task1, task2])

        # Solve copy_for_fixed_solution()'s model
        new_rand_model = rand_model.copy_for_fixed_solution(solution)
        result2 = new_rand_model.solve(display=False)
        assert result2.status.value == "Optimal"
        assert result2.objective == 3
        assert result2.best.tasks[0] == task1
        assert result2.best.tasks[1] == task2

    def test_copy_for_solution_optional_task_not_present(self):
        """Handles an optional task that is not present in the solution."""
        rand_model = one_machine_optional_task()

        # Create solution with the optional task not present
        task1 = TaskData(mode=0, resources=[0], start=2, end=3, present=False)
        task2 = TaskData(mode=1, resources=[0], start=0, end=2)
        solution = Solution(tasks=[task1, task2])

        # Solve copy_for_fixed_solution()'s model
        new_rand_model = rand_model.copy_for_fixed_solution(solution)
        result2 = new_rand_model.solve(display=False)
        task2.mode = 0  # Manually adjust mode index
        assert result2.status.value == "Optimal"
        assert result2.objective == 2
        assert len(new_rand_model.tasks) == 1
        assert result2.best.tasks[0] == task2  # Only task2 should be present


def full_random_model() -> (
    tuple[RandomModel, dict[str, object], dict[str, dict[str, int]]]
):
    """
    Creates a RandomModel with all possible random parameters.
    """
    rand_model = RandomModel()

    count_rvs = 0
    means: dict[str, dict[str, int]] = defaultdict(dict)

    def make_rv(obj_name: str, attr_name: str) -> CustomRV | Bernoulli:
        """
        Create a CustomRV with unique means.
        """
        nonlocal count_rvs
        count_rvs += 1
        if attr_name == "optional":
            means[obj_name][attr_name] = 0
            return Bernoulli(p=0.5)
        else:
            means[obj_name][attr_name] = count_rvs
            return CustomRV([count_rvs - 1, count_rvs + 1], [0.5, 0.5])

    job = rand_model.add_job(
        weight=make_rv("job", "weight"),
        release_date=make_rv("job", "release_date"),
        due_date=make_rv("job", "due_date"),
        deadline=make_rv("job", "deadline"),
    )

    task1 = rand_model.add_task(
        job=job,
        earliest_start=make_rv("task1", "earliest_start"),
        latest_start=make_rv("task1", "latest_start"),
        earliest_end=make_rv("task1", "earliest_end"),
        latest_end=make_rv("task1", "latest_end"),
        optional=make_rv("task1", "optional"),
    )
    task2 = rand_model.add_task(job=job)

    machine1 = rand_model.add_machine(
        breaks=[
            (0, make_rv("machine1", "breaks[0][1]")),
            (make_rv("machine1", "breaks[1][0]"), 100),
        ],
    )
    machine2 = rand_model.add_machine()

    mode = rand_model.add_mode(
        task1,
        [machine1, machine2],
        duration=make_rv("mode", "duration"),
        demands=[make_rv("mode", "demands[0]"), 2],
    )

    break1 = make_rv("renewable", "breaks[0][0]")
    count_rvs += 3  # Ensure break2 > break1
    break2 = make_rv("renewable", "breaks[0][1]")
    renewable = rand_model.add_renewable(
        capacity=make_rv("renewable", "capacity"),
        breaks=[(break1, break2), (1000, 1002)],
    )

    break1 = make_rv("non_renewable", "breaks[0][1]")
    count_rvs += 3  # Ensure non-overlapping breaks
    break2 = make_rv("non_renewable", "breaks[1][0]")
    non_renewable = rand_model.add_non_renewable(
        capacity=make_rv("non_renewable", "capacity"),
        breaks=[(0, break1), (break2, 200)],
    )

    sbs = rand_model.add_start_before_start(
        task1, task2, delay=make_rv("sbs", "delay")
    )
    sbe = rand_model.add_start_before_end(
        task1, task2, delay=make_rv("sbe", "delay")
    )
    ebs = rand_model.add_end_before_start(
        task1, task2, delay=make_rv("ebs", "delay")
    )
    ebe = rand_model.add_end_before_end(
        task1, task2, delay=make_rv("ebe", "delay")
    )

    setup = rand_model.add_setup_time(
        machine1, task1, task2, duration=make_rv("setup", "duration")
    )

    pyjobshop_objects = {
        "job": job,
        "task1": task1,
        "machine1": machine1,
        "mode": mode,
        "renewable": renewable,
        "non_renewable": non_renewable,
        "sbs": sbs,
        "sbe": sbe,
        "ebs": ebs,
        "ebe": ebe,
        "setup": setup,
    }

    assert pyjobshop_objects.keys() == means.keys()

    return rand_model, pyjobshop_objects, means


class TestRVsHandlingRandomModel:
    """
    Tests handling of DiscreteRVs in RandomModel.
    """

    @staticmethod
    def compare_relative_to_mean(means, pyjobshop_objects, offset: int = 0):
        """
        Compare all params in pyjobshop_objects to their means plus offset.
        """
        for obj_name, attrs in means.items():
            obj = pyjobshop_objects[obj_name]
            for attr, mean in attrs.items():
                # Determine offset correction for optional boolean parameter
                # (to deal with their different support, {mean=0, 1} vs.
                #  {mean-1, mean, mean+1} for optional and others, resp.)
                is_boolean = attr == "optional"
                below_support = offset <= -1
                boolean_correction = is_boolean and below_support

                name, indices = RandomParams.parse_flat_param_name(attr)
                result = getattr(obj, name)
                for index in indices:
                    result = result[index]
                exp_result = mean + offset + boolean_correction
                if result != exp_result:
                    print(
                        f"Mismatch in {obj_name}.{attr}: "
                        f"expected {exp_result}, got {result}"
                    )
                assert result == exp_result

    def test_default(self):
        """
        Test that all DiscreteRVs default to their mean values.
        """
        rand_model, pyjobshop_objects, means = full_random_model()

        self.compare_relative_to_mean(means, pyjobshop_objects)

    def test_set_mean_data(self):
        """
        Test that parameters are set to mean values after random sampling.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_random_data()  # Disturb with random data
        rand_model.set_mean_data()

        self.compare_relative_to_mean(means, pyjobshop_objects)

    def test_set_quantile_1(self):
        """
        Test set_quantile_data(1) sets all RV params to their max values.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_quantile_data(1)

        self.compare_relative_to_mean(means, pyjobshop_objects, 1)

    def test_set_quantile_0(self):
        """
        Test set_quantile_data(0) sets all RV params to their min values.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_quantile_data(0)

        self.compare_relative_to_mean(means, pyjobshop_objects, -2)

    def test_set_quantile_small(self):
        """
        Test set_quantile_data(0) sets all RV params to their min values.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_quantile_data(0.01)

        self.compare_relative_to_mean(means, pyjobshop_objects, -1)

    def test_set_data_mean(self):
        """
        Test that set_data("mean") sets params to their mean values.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_random_data()
        rand_model.set_data("mean")

        self.compare_relative_to_mean(means, pyjobshop_objects)

    def test_set_data_quantile(self):
        """
        Test that set_data(1.0) sets params to their max values.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_data(1.0)

        self.compare_relative_to_mean(means, pyjobshop_objects, 1)

    def test_set_data_quantile_zero(self):
        """
        Test that set_data(0.0) sets params to their min values.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_data(0.0)

        self.compare_relative_to_mean(means, pyjobshop_objects, -2)

    def test_set_data_invalid(self):
        """
        Test that set_data raises ValueError for invalid input.
        """
        rand_model, _, _ = full_random_model()
        with pytest.raises(ValueError):
            rand_model.set_data("invalid")

    def test_reset_rngs(self):
        """
        Test that resetting RNGs produces different random samples.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        params_rvs = rand_model._random_params._owner_id_to_params_rvs

        for obj_name, attrs in means.items():
            obj_id = id(pyjobshop_objects[obj_name])
            for attr, mean in attrs.items():
                if attr == "optional":
                    rv = Bernoulli(p=0.5)
                else:
                    rv = CustomRV([mean - 1, mean + 1], [0.5, 0.5])
                rv_param = params_rvs[obj_id][attr]

                assert rv_param == rv

                rand_model.set_random_data()
                assert rv_param != rv

                rand_model.reset_rngs()
                assert rv_param == rv

    def test_returns_correct_type(self):
        """
        Test that all add_* methods return the correct PyJobShop object types.
        """
        rand_model, pyjobshop_objects, means = full_random_model()

        assert isinstance(pyjobshop_objects["job"], Job)
        assert isinstance(pyjobshop_objects["task1"], Task)
        assert isinstance(pyjobshop_objects["machine1"], Machine)
        assert isinstance(pyjobshop_objects["mode"], Mode)
        assert isinstance(pyjobshop_objects["renewable"], Renewable)
        assert isinstance(pyjobshop_objects["non_renewable"], NonRenewable)
        assert isinstance(pyjobshop_objects["setup"], SetupTime)
        assert isinstance(pyjobshop_objects["sbs"], StartBeforeStart)
        assert isinstance(pyjobshop_objects["sbe"], StartBeforeEnd)
        assert isinstance(pyjobshop_objects["ebs"], EndBeforeStart)
        assert isinstance(pyjobshop_objects["ebe"], EndBeforeEnd)

    def test_set_param_to_mean(self):
        """
        Test that set_param_to_mean sets a specific parameter to its mean.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_quantile_data(1)  # Set all to max first

        # Job weight should be at max (mean + 1)
        job: Job = pyjobshop_objects["job"]
        assert job.weight == means["job"]["weight"] + 1

        # Set only weight to mean
        rand_model.set_param_to_mean(job, "weight")

        # Weight should now be at mean
        assert job.weight == means["job"]["weight"]
        # Other params should still be at max
        assert job.release_date == means["job"]["release_date"] + 1
        assert job.due_date == means["job"]["due_date"] + 1

    def test_set_param_to_mean_nested(self):
        """
        Test that set_param_to_mean works with nested parameters.
        """
        rand_model, pyjobshop_objects, means = full_random_model()
        rand_model.set_quantile_data(1)  # Set all to max first

        # Machine breaks should be at max
        machine1: Machine = pyjobshop_objects["machine1"]
        assert machine1.breaks[0][1] == means["machine1"]["breaks[0][1]"] + 1

        # Set only breaks[0][1] to mean
        rand_model.set_param_to_mean(machine1, "breaks[0][1]")

        # This param should now be at mean
        assert machine1.breaks[0][1] == means["machine1"]["breaks[0][1]"]
        # Other params should still be at max
        assert machine1.breaks[1][0] == means["machine1"]["breaks[1][0]"] + 1

    def test_set_param_to_quantile(self):
        """
        Test that set_param_to_quantile sets a specific parameter to quantile.
        """
        rand_model, pyjobshop_objects, means = full_random_model()

        # Job weight should be at mean
        job: Job = pyjobshop_objects["job"]
        assert job.weight == means["job"]["weight"]

        # Set only weight to quantile 1 (max)
        rand_model.set_param_to_quantile(job, "weight", 1)

        # Weight should now be at max
        assert job.weight == means["job"]["weight"] + 1
        # Other params should still be at mean
        assert job.release_date == means["job"]["release_date"]
        assert job.due_date == means["job"]["due_date"]

    def test_set_param_to_quantile_nested(self):
        """
        Test that set_param_to_quantile works with nested parameters.
        """
        rand_model, pyjobshop_objects, means = full_random_model()

        # Mode demands should be at mean
        mode: Mode = pyjobshop_objects["mode"]
        assert mode.demands[0] == means["mode"]["demands[0]"]

        # Set only demands[0] to quantile 0 (min)
        rand_model.set_param_to_quantile(mode, "demands[0]", 0)

        # This param should now be at min (mean - 2)
        assert mode.demands[0] == means["mode"]["demands[0]"] - 2
        # Other params should still be at mean
        assert mode.duration == means["mode"]["duration"]

    def test_set_param_to_random(self):
        """
        Test that set_param_to_random sets specific parameter to random value.
        """
        rand_model, pyjobshop_objects, means = full_random_model()

        # Job weight should be at mean
        job: Job = pyjobshop_objects["job"]
        mean = means["job"]["weight"]
        assert job.weight == mean

        # Sample multiple times to check randomness
        rv = CustomRV([mean - 1, mean + 1], [0.5, 0.5])
        for _ in range(5):
            # Check whether random weights are as expected
            rand_model.set_param_to_random(job, "weight")
            expected_weight = rv.rvs()[0]
            assert job.weight == expected_weight

            # Other params should still be at mean
            assert job.release_date == means["job"]["release_date"]
            assert job.due_date == means["job"]["due_date"]

    def test_set_param_to_random_nested(self):
        """
        Test that set_param_to_random works with nested parameters.
        """
        rand_model, pyjobshop_objects, means = full_random_model()

        # Renewable breaks should be at mean
        renewable: Renewable = pyjobshop_objects["renewable"]
        mean = means["renewable"]["breaks[0][0]"]
        assert renewable.breaks[0][0] == mean

        # Sample multiple times to check randomness
        rv = CustomRV([mean - 1, mean + 1], [0.5, 0.5])
        for _ in range(5):
            # Check whether random weights are as expected
            rand_model.set_param_to_random(renewable, "breaks[0][0]")
            expected_break = rv.rvs()[0]
            assert renewable.breaks[0][0] == expected_break

            # Other params should still be at mean
            assert renewable.capacity == means["renewable"]["capacity"]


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


class TestWithMeansAndStoreRVsDecorator:
    """
    Tests for the _with_means_and_store_rvs decorator using add_job.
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
        """
        rand_model = RandomModel()

        job_rvs = {
            "weight": CustomRV([0, 2], [0.5, 0.5]),
            "release_date": CustomRV([1, 3], [0.5, 0.5]),
            "deadline": CustomRV([2, 4], [0.5, 0.5]),
            "due_date": CustomRV([3, 5], [0.5, 0.5]),
        }

        job = rand_model.add_job(**job_rvs)

        # All should use means
        assert job.weight == 1
        assert job.release_date == 2
        assert job.deadline == 3
        assert job.due_date == 4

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


find_schedule_per_resource = SimCPModel.find_schedule_per_resource


def test_two_machines_with_random_optional_task():
    """
    Test that a task with a random optional parameter can be assigned to
    two machines without errors.
    """
    rand_model = two_machines_with_random_optional_task()

    # With means: 2nd task is not optional and thus present
    result = rand_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert result.objective == 2
    assert schedule[0] == [0]
    assert schedule[1] == [1]

    # With quantile of 1.0: 2nd task is optional so not present
    rand_model.set_quantile_data(1.0)
    result = rand_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert result.objective == 1
    assert schedule[0] == []
    assert schedule[1] == [0]

    # With first sample: 2nd task is optional so not present
    rand_model.set_random_data()
    result = rand_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert result.objective == 1
    assert schedule[0] == []
    assert schedule[1] == [0]

    # With 2nd sample: 2nd task is not optional and thus present
    rand_model.set_random_data()
    result = rand_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert result.objective == 2
    assert schedule[0] == [0]
    assert schedule[1] == [1]
