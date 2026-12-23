# Explanation

Explanation is concept-oriented and focuses on why things are designed in a
certain way.

Use this section to understand trade-offs and modeling choices.

## Suggested topics

- Deterministic representations of random durations.
- Why and when to use SAA or simulation-based methods.
- Design of elite-set based simheuristics.

## List of things to discuss

- Design choices:
  - SimPyJobShop is a wrapper around PyJobShop. The use of PyJobShop allows us to leverage the power of constraint programming for solving the deterministic version of the scheduling problem, while the simulation component allows us to evaluate the performance of the solutions under uncertainty.
  - By introducing uncertainty, we create challenges regarding infeasibilities: A simulated scenario may be infeasible due to the samples from random variables. We could show an example here. 
  - In SAA, we do not have a feature yet to model makespan and max_tardiness. Since these objectives can not be represented by a sum of scenario objectives, making it less trivial to model.