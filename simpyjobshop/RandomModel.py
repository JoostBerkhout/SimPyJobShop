from itertools import chain
from typing import Iterable

from pyjobshop import MAX_VALUE, Model
from simpyjobshop.DiscreteRV import Constant, DiscreteRV
from simpyjobshop.RandomEntity import (
    RandomEntity,
    RandomJob,
    RandomSetupTime,
    RandomTask,
)


class RandomModel(Model):
    """
    Extension of PyJobShop Model to support random job, task, and setup times.
    """

    def __init__(self):
        super().__init__()
        self.job_to_rand_job: dict[int, RandomJob] = {}
        self.task_to_rand_task: dict[int, RandomTask] = {}
        self.rand_setup_times: dict[int, RandomSetupTime] = {}

    @property
    def all_random_entities(self) -> Iterable[RandomEntity]:
        return chain(
            self.job_to_rand_job.values(),
            self.task_to_rand_task.values(),  # type: ignore
            self.rand_setup_times.values(),  # type: ignore
        )

    @staticmethod
    def _to_distribution(duration: int | DiscreteRV) -> DiscreteRV:
        if isinstance(duration, DiscreteRV):
            return duration
        elif isinstance(duration, int):
            return Constant(duration)
        raise TypeError("Duration must be an int or DiscreteRV.")

    # def copy(self):
    #     new_model = RandomModel()
    #
    #     for rand_job in self.job_to_rand_job.values():
    #         new_rand_job = new_model.add_job(
    #             duration=rand_job.distributions["duration"].copy(),
    #             release_date=rand_job.entity.release_time,
    #             weight=rand_job.distributions["weight"].copy(),
    #             )
    #         new_rand_job.entity.duration = rand_job.entity.duration
    #         new_rand_job.entity.weight = rand_job.entity.weight
    #
    #     for rand_task in self.task_to_rand_task.values():
    #         job_idx = rand_task.entity.job_idx
    #         rand_job = None
    #         if job_idx is not None:
    #             job = new_model.jobs[job_idx]
    #             rand_job = new_model.job_to_rand_job[id(job)]
    #         _rand_task = new_model.add_task(
    #             duration=rand_task.distributions["duration"].copy(),
    #             rand_job=rand_job,
    #             )
    #         _rand_task.entity.duration = rand_task.entity.duration
    #
    #     for t1_idx, t2_idx in self.setup_times.keys():
    #         rand_task1 = new_model.task_to_rand_task[t1_idx]
    #         rand_task2 = new_model.task_to_rand_task[t2_idx]
    #         dist = self.rand_setup_times.distributions[t1_idx, t2_idx]
    #         new_model.add_setup_time(rand_task1, rand_task2, dist.copy())
    #
    #     return new_model

    def add_job(
        self,
        weight: int | DiscreteRV = 1,
        release_date: int | DiscreteRV = 0,
        deadline: int | DiscreteRV = MAX_VALUE,
        due_date: int | DiscreteRV | None = None,
        *,
        name: str = "",
    ) -> RandomJob:
        """
        Adds a (random) job to the model. If a random variable is given, the
        job attribute will be set to its means cast to int initially.
        """
        if due_date is None:
            due_date = deadline
        distributions = {
            "weight": self._to_distribution(weight),
            "release_date": self._to_distribution(release_date),
            "deadline": self._to_distribution(deadline),
            "due_date": self._to_distribution(due_date),
        }
        means_distrs = {k: int(v.mean()) for k, v in distributions.items()}
        job = super().add_job(**means_distrs, name=name)
        rand_job = RandomJob(job, distributions)
        self.job_to_rand_job[id(job)] = rand_job
        return rand_job

    def set_mean_data(self):
        for rand_entity in self.all_random_entities:
            rand_entity.set_mean_values()

    def set_percentile_data(self, p: float = 0.5):
        for rand_entity in self.all_random_entities:
            rand_entity.set_percentiles(p)

    def set_random_data(self):
        for rand_entity in self.all_random_entities:
            rand_entity.set_random_values()

    def reset_rngs(self):
        for rand_entity in self.all_random_entities:
            rand_entity.reset_rngs()
