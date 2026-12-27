# What SimPyJobShop does

In a deterministic scheduling problem, all processing times and other inputs
are known in advance. In practice they often are not. A task takes longer
than planned, or an order arrives late, and a schedule that is optimal for
the expected values can then perform poorly. SimPyJobShop looks for
schedules that perform well on average over the uncertainty.

## Optimize a deterministic version, then simulate

The expected objective of a schedule can rarely be computed exactly.
SimPyJobShop therefore optimizes deterministic versions of the problem, in
which each random variable is replaced by one value, such as its mean or a
quantile. [PyJobShop](https://pyjobshop.org) solves such a version with the
constraint programming solver OR-Tools CP-SAT.

Promising schedules are then simulated. Each simulation run samples all
random variables, keeps the assignment of tasks to resources and their order
fixed, and lets CP-SAT compute the start and end times that follow. The mean
objective over these runs estimates how good the schedule is. Because the
same model is used for optimizing and for simulating, you only model the
problem once. The schedules with the best estimated means are kept in an
elite set, and the one with the best estimated mean is returned at the end.
Simulation only estimates how good a schedule is, so this is the best
estimate, not a guarantee.

## The simheuristics

The methods differ in which deterministic version they optimize and when
they simulate:

- `DeterministicOptimization` solves one deterministic version and does not
  simulate. It is the baseline.
- `StandardSimheuristic` optimizes one deterministic version and simulates
  each new best schedule during the search.
- `SimLastHeuristic` collects promising schedules without simulating them,
  and simulates only the best ones at the end.
- `SimNearOptimum` lists the best schedules of the deterministic version
  one by one, and simulates each.
- `DynamicSimheuristic` switches between several quantiles during the
  search, and picks the ones that led to better simulated schedules more
  often. This is the method of the
  [WSC 2026 paper](https://3449182.fs1.hubspotusercontent-na1.net/hubfs/3449182/2026%20WSC%20Stamped%20Papers/26WSC-inv199.pdf).
- `SAA` (sample average approximation) puts several sampled scenarios into
  one model, minimizes their average objective, and then simulates the
  result. It raises an error for the makespan and maximum tardiness
  objectives for now. Both take a maximum, and PyJobShop takes it over the
  whole model, so in the combined model it would cover all scenarios at once
  instead of each scenario separately. Total tardiness has no such problem,
  because PyJobShop computes it per job and sums it. Issue
  [#45](https://github.com/JoostBerkhout/SimPyJobShop/issues/45) works on supporting both objectives.

In the experiments of that paper, on five problem types, no method wins
everywhere. The dynamic simheuristic does best when tardiness is penalized,
and the simulate-last heuristic is a strong baseline across problem types.
Section 3 of the paper describes the dynamic simheuristic in detail, and
the [dynamic simheuristic](../examples/dynamic_simheuristic.ipynb) example
compares it with three other methods on a small flow shop.
