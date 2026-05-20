# Reinforcement Learning GridWorld Practice

This repository is my implementation of the course/book content from:

[MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)

Current progress: finished up to `chapter9-1`.

The code is organized around one GridWorld problem. Different reinforcement
learning algorithms learn on the same environment.

## Files

- `Reinforcement_learning_gridworld.py`: GridWorld class, transition rule and render
- `Reinforcement_learning_algorithm.py`: Bellman update, MC, TD, SARSA, Q-learning
- `Reinforcement_learning_main.py`: initialize GridWorld and choose method
- `Reinforcement_learning_findpath.py`: TD / SARSA / Q-learning experiment entry
- `Reinforcement_learning_valuefunction_approximation.py`: value function approximation experiment entry
- `input_params.txt`: default parameters

## Current Algorithms

- value iteration
- policy iteration
- MC basic
- MC exploring starts
- MC epsilon greedy
- TD basic
- SARSA
- expected SARSA
- n-step SARSA
- Q-learning

`TD_linear` and `function_value` are currently placeholders for the following
value function approximation part.

## Run

```bash
python Reinforcement_learning_main.py
```

Default method:

```text
value iteration
```

Run another method:

```bash
python Reinforcement_learning_main.py --method "Q learning" --loop-time 100
```

Run without plot:

```bash
python Reinforcement_learning_main.py --method "Q learning" --loop-time 100 --no-render
```
