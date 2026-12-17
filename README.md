# artificial-intelligence

Four assignments from the introductory AI course at UCLouvain (2021), in Python. They build on the
AIMA (*Artificial Intelligence: A Modern Approach*) code base.

| Folder | Topic |
|---|---|
| `uninformed-search-KnightProblem/` | Uninformed search on a knight problem (`knight.py`) |
| `informed-heuristic-search-blocking-problem/` | Informed search with heuristics on a blocks problem (`blocks.py`), with instances `a01` to `a10` |
| `local-search-and-propositional-logic/` | Bin packing by local search; colour-grid problem as propositional logic |
| `adversarial-search-seega/` | An agent for the board game Seega (`agent.py`), using adversarial search |

## How I approached it

The four assignments built on each other:

- **Knight problem (uninformed search).** The strategy has no information beyond the problem
  definition, so the challenge was to foresee a winning strategy that finds the solution without
  wasting time.
- **Blocking problem (informed search).** I looked for one solution that could be applied across
  different scenarios, which introduced the idea of a policy.
- **Local search and propositional logic.** The work here was to identify the rules of a problem
  and code them.
- **Seega (adversarial search).** The hardest one, because the objective is to win and every move
  opens millions of possibilities. How to forge an agent with machine learning and how to train it
  was something I could not manage in this project. I came back to it later in a decision-making
  course, using reinforcement learning.

`search.py` and `utils.py` are the AIMA helper modules supplied by the course.
Not maintained. Kept as a record of the coursework.
