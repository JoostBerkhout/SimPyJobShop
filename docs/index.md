# SimPyJobShop

SimPyJobShop finds schedules that perform well when processing times,
release dates or other parameters are uncertain. It combines constraint programming
with simulation, and accompanies the paper
[Dynamic Simheuristics for Stochastic Scheduling Problems](https://3449182.fs1.hubspotusercontent-na1.net/hubfs/3449182/2026%20WSC%20Stamped%20Papers/26WSC-inv199.pdf)
(Winter Simulation Conference 2026).

## Built on PyJobShop

You model a scheduling problem in SimPyJobShop the same way as in
[PyJobShop](https://pyjobshop.org). The one difference is that you start from
a `RandomModel` instead of a `Model`, so every PyJobShop model works as it
is. On top of that, parameters can be random variables, such as a processing
time that follows a Poisson distribution.

The two packages split the work:

- How to model a scheduling problem is covered by the
  [PyJobShop documentation](https://pyjobshop.org).
- How to optimize and simulate it under uncertainty, with simheuristics, is
  covered here.

## Where to start

- [What SimPyJobShop does](getting-started/introduction.md) briefly explains
  the idea.
- [From PyJobShop to SimPyJobShop](getting-started/from-pyjobshop.md) turns
  PyJobShop's simple example into a SimPyJobShop model, and lists the
  parameters that can be random.
- The [simple example](examples/simple_example.ipynb) goes from a model to a
  simulated schedule.
