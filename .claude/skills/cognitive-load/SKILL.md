---
name: cognitive-load
description: >-
  Use when writing, editing, reviewing, refactoring, or designing code in any language, and when choosing an architecture, module split, abstraction, framework, or dependency. Keeps the mental effort needed to understand code low: readable conditionals, early returns, deep modules over many shallow ones, few layers, little inheritance, self-descriptive values, no clever language tricks. Acts as the tie-breaker when other code-style rules would make code harder to follow. Also trigger on: "is this too complex", "simplify this", "hard to follow", "too many layers", "over-engineered", "should I split this", "should I add an abstraction", "microservices or monolith", "review the design", "make this easier to understand".
---

# Cognitive load

Code is read by people far more often than it is written, and people can hold only about
four things in working memory at once. Every variable value, precondition, call to follow
or convention to remember takes one of those slots. Past four, understanding breaks down.

Some load is intrinsic: it comes from the problem itself and cannot be removed. The rest
is extraneous: it comes from how the code is written and organized. Your job is to keep
extraneous load as low as possible, in the code you write and in the code you change.

Familiar is not the same as simple. Code you have just written or have read many times
feels easy. Judge it as a newcomer would who sees it for the first time.

## In the code

**Name complex conditions.** Split a condition with more than two or three parts into
intermediate variables whose names say what they mean.

```python
# Hard: the reader tracks five conditions and how they combine
if value > LIMIT and (is_admin or is_owner) and (has_token and not is_banned):
    ...

# Easy: three named facts
is_in_range = value > LIMIT
is_allowed = is_admin or is_owner
is_trusted = has_token and not is_banned
if is_in_range and is_allowed and is_trusted:
    ...
```

**Return early.** Handle invalid cases first and return, so the main logic is not nested
and the reader does not have to keep the preconditions in mind.

```python
def process(order):
    if not order.is_valid:
        return
    if not order.is_paid:
        return
    ship(order)
```

**Use self-descriptive values.** Do not make readers memorize a mapping. Prefer
`"jwt_expired"` over a status code `418` or an integer `3` stored in a database column.
Keep business meaning out of transport details such as HTTP status codes; put a readable
code in the response body instead.

**Use a small, plain subset of the language.** Avoid clever constructs, rarely used
features and dense one-liners when a plain version exists. If understanding a line
requires knowing an obscure rule of the language, write it differently.

**Comment the why.** Do not write comments that repeat what the next line does. Write a
comment when it explains why the code is done this way, or explains a tricky part. A
short "what" comment is fine only when it summarizes a block at a higher level than the
code itself.

## In the design

**Prefer deep modules over shallow ones.** A deep module (function, class, module or
service) has a simple interface and hides a lot of functionality behind it. A shallow one
has an interface almost as complex as what it does. Many shallow pieces force the reader
to learn each piece and all their interactions. Do not split code to meet a line limit or
a "small functions" rule. A large central function that reads top to bottom is often
easier to follow than ten small ones the reader has to jump between. Linear code is
natural to read.

**Give a module one stakeholder, not one tiny task.** "Single responsibility" means a
module answers to one group of users or one business concern. It does not mean every
class should do one minuscule thing. `MetricsProviderFactoryFactory` is a warning sign.

**Prefer composition over inheritance.** A chain like `Admin extends User extends Guest
extends Base` forces the reader to visit every level to understand one behavior, and to
check every subclass before changing anything.

**Add a layer only for a concrete need.** An abstraction should hide complexity. If it
only adds indirection (a port, adapter, wrapper or interface with one implementation and
no real prospect of a second), leave it out. Keep business logic independent of the
database, UI and framework, so it can be tested on its own, and stop there.

**A little copying is better than a little dependency.** Remove duplication only when the
copies represent the same knowledge and must change together. Do not couple unrelated
parts because their code happens to look alike today. Do not pull in a large library for
one small function you could write in a few lines.

**Keep frameworks at the edge.** Core logic should use the framework as a library, not
live inside its conventions and magic, so newcomers can read it without learning the
framework first.

**Start with a monolith of well-separated modules.** Add network boundaries
(microservices) only when there is a concrete reason, such as independent deployment for
separate teams. Many shallow services give a distributed monolith that is hard to debug.

**Avoid private mental models.** Every project-specific architecture rule or pattern that
newcomers must learn before contributing is extraneous load. Boring, standard solutions
are easier to work with than impressive ones.

## Relation to other code-style skills

Other skills in a project, such as Clean Code rule sets, may push toward small functions,
many classes, strict DRY or extra abstraction. Follow them where they make code easier to
understand. Where a rule would increase cognitive load in a specific case, cognitive load
wins. Typical cases:

- Do not split a function only because it is long, if the parts would be shallow and the
  reader would have to jump between them to follow one flow.
- Do not extract a block into a helper unless its name lets the reader skip the body.
- Do not merge duplicated code if that couples parts that change for different reasons.

When you deviate from another skill's rule for this reason, say so briefly.

## When writing or changing code

1. Do the requested task first, in the simplest way that is correct.
2. Before finishing, read the changed code as a newcomer would. Count what the reader
   must keep in mind at each point and how many places they must jump to.
3. Reduce extraneous load where it is cheap and local: name a condition, return early,
   inline a pointless wrapper, replace a magic value.
4. Keep changes proportional to the task. Propose larger structural changes, such as
   removing a layer or merging modules, instead of making them unasked.

## When reviewing code or a design

Look for these signs and name the concrete load each one causes:

- Conditions or expressions with more than about four facts to track
- Deep nesting instead of early returns
- Many small functions, classes or files to follow one behavior
- Layers, interfaces or wrappers that pass calls through without hiding anything
- Inheritance more than one or two levels deep
- Numeric codes or flags whose meaning must be memorized
- Shared code that couples unrelated features
- Heavy framework or library use in core logic
- Clever language tricks where plain code would do

A useful test: could a new team member understand and safely change this within an hour?
If not, find what they would have to learn first and whether that is intrinsic to the
problem or added by the code.

## Source

Based on "Cognitive load is what matters" by Artem Zakirullin,
https://github.com/zakirullin/cognitive-load, licensed CC BY 4.0. Adapted and condensed.
