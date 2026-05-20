from collections import deque
import random

import torch


def bellman(grid1):
    """
    One-step Bellman update under the current policy.
    This corresponds to one value update step.
    """

    new_value = torch.zeros_like(grid1.value)

    for i in range(grid1.row):
        for j in range(grid1.col):
            action = int(grid1.policy[i][j].item())
            ni, nj, reward = grid1.transition(i, j, action)

            new_value[i][j] = reward + grid1.gamma * grid1.value[ni][nj]

    grid1.value = new_value


def bellman_iteration(grid1):
    """
    Iterative policy evaluation.
    Evaluate the current policy until the value function converges.
    """

    tol = 1e-6
    diff = float("inf")

    while diff >= tol:
        old_value = grid1.value.clone()
        new_value = torch.zeros_like(grid1.value)

        for i in range(grid1.row):
            for j in range(grid1.col):
                action = int(grid1.policy[i][j].item())
                ni, nj, reward = grid1.transition(i, j, action)

                new_value[i][j] = reward + grid1.gamma * old_value[ni][nj]

        grid1.value = new_value
        diff = torch.max(torch.abs(grid1.value - old_value)).item()


def PU(grid1):
    """
    Policy update / policy improvement.
    """

    for i in range(grid1.row):
        for j in range(grid1.col):
            for k in grid1.action_space.keys():
                ni, nj, reward = grid1.transition(i, j, k)
                grid1.action_value[i][j][k] = reward + grid1.gamma * grid1.value[ni][nj]
    grid1.policy = torch.argmax(grid1.action_value, dim=-1)


def VU(grid1):
    bellman(grid1)


def PE(grid1):
    bellman_iteration(grid1)


def PI(grid1):
    PU(grid1)


def MC_basic(grid1):
    episode_length = grid1.row * grid1.col
    new_value = torch.zeros_like(grid1.value)
    for i in range(grid1.row):
        for j in range(grid1.col):
            i_tmp, j_tmp = i, j
            for k in range(episode_length):
                i_tmp, j_tmp, reward = grid1.transition(i_tmp, j_tmp, grid1.policy[i_tmp][j_tmp])
                new_value[i][j] += (grid1.gamma ** k) * reward
    grid1.value = new_value


def MC_exploring_states(grid1):
    episode_length = grid1.row * grid1.col * 5

    action_return_sum = torch.zeros_like(grid1.action_value)
    action_visit_count = torch.zeros_like(grid1.action_value)

    unvisited_pool = set()

    for i in range(grid1.row):
        for j in range(grid1.col):
            for action in grid1.action_space.keys():
                unvisited_pool.add((i, j, action))

    def generate_episode(i_start, j_start, action_start):
        episode = []

        i_cur, j_cur = i_start, j_start
        action_cur = action_start

        for _ in range(episode_length):
            i_next, j_next, reward = grid1.transition(
                i_cur, j_cur, action_cur
            )

            episode.append((i_cur, j_cur, action_cur, reward))

            i_cur, j_cur = i_next, j_next
            action_cur = int(grid1.policy[i_cur][j_cur].item())

        return episode

    while len(unvisited_pool) > 0:

        i_start, j_start, action_start = random.choice(list(unvisited_pool))

        episode = generate_episode(i_start, j_start, action_start)

        for i_visited, j_visited, action_visited, _ in episode:
            unvisited_pool.discard((i_visited, j_visited, action_visited))

        G = 0

        for i_state, j_state, action, reward in reversed(episode):
            G = reward + grid1.gamma * G

            action_return_sum[i_state][j_state][action] += G
            action_visit_count[i_state][j_state][action] += 1

    grid1.action_value = action_return_sum / torch.clamp(action_visit_count, min=1)
    grid1.policy = torch.argmax(grid1.action_value, dim=-1)


def MC_epsilon_greedy(grid1, num_episodes=None, episode_length=None):
    if num_episodes is None:
        num_episodes = grid1.action_value.numel() * 50
    if episode_length is None:
        episode_length = grid1.row * grid1.col * 10
    epsilon = grid1.epsilon

    action_return_sum = torch.zeros_like(grid1.action_value)
    action_visit_count = torch.zeros_like(grid1.action_value)

    def epsilon_greedy_action(i_cur, j_cur):
        if random.random() < epsilon:
            return random.choice(list(grid1.action_space.keys()))
        else:
            return int(grid1.policy[i_cur][j_cur].item())

    def generate_episode(i_start, j_start, action_start):
        episode = []

        i_cur, j_cur = i_start, j_start
        action_cur = action_start

        for _ in range(episode_length):
            i_next, j_next, reward = grid1.transition(
                i_cur, j_cur, action_cur
            )

            episode.append((i_cur, j_cur, action_cur, reward))

            i_cur, j_cur = i_next, j_next
            action_cur = epsilon_greedy_action(i_cur, j_cur)

        return episode

    for _ in range(num_episodes):

        i_start = random.randint(0, grid1.row - 1)
        j_start = random.randint(0, grid1.col - 1)
        action_start = random.choice(list(grid1.action_space.keys()))

        episode = generate_episode(i_start, j_start, action_start)

        G = 0

        for i_state, j_state, action, reward in reversed(episode):
            G = reward + grid1.gamma * G

            action_return_sum[i_state][j_state][action] += G
            action_visit_count[i_state][j_state][action] += 1

        grid1.action_value = action_return_sum / torch.clamp(action_visit_count, min=1)
        grid1.policy = torch.argmax(grid1.action_value, dim=-1)


def TD(grid1, visit_count):

    max_step = 50
    i_cur, j_cur = grid1.start[0]

    for _ in range(max_step):
        visit_count[i_cur][j_cur] += 1
        action = grid1.policy[i_cur][j_cur]
        alpha = 1 / visit_count[i_cur][j_cur]
        i_next, j_next, reward = grid1.transition(i_cur, j_cur, action)
        td_target = reward + grid1.gamma * grid1.value[i_next][j_next]
        td_error = td_target - grid1.value[i_cur][j_cur]

        grid1.value[i_cur][j_cur] += alpha * td_error
        i_cur, j_cur = i_next, j_next

        if (i_next, j_next) == grid1.target[0]:
            break


def sarsa(grid1, visit_count):
    max_step = 100
    i_cur, j_cur = grid1.start[0]
    action = grid1.policy[i_cur][j_cur]
    for _ in range(max_step):
        i_next, j_next, reward = grid1.transition(i_cur, j_cur, action)
        visit_count[i_cur][j_cur][action] += 1
        alpha = grid1.fixed_lr

        if (i_next, j_next) == grid1.target[0]:
            td_target = reward
            td_error = td_target - grid1.action_value[i_cur][j_cur][action]
            grid1.action_value[i_cur][j_cur][action] += alpha * td_error
            break

        next_action = grid1.epsilon_greedy(i_next, j_next)

        td_target = reward + grid1.gamma * grid1.action_value[i_next][j_next][next_action]
        td_error = td_target - grid1.action_value[i_cur][j_cur][action]

        grid1.action_value[i_cur][j_cur][action] += alpha * td_error

        i_cur, j_cur = i_next, j_next
        action = next_action

    grid1.policy = torch.argmax(grid1.action_value, dim=-1)


def expected_sarsa(grid1, visit_count):
    max_step = 100
    i_cur, j_cur = grid1.start[0]

    action = grid1.epsilon_greedy(i_cur, j_cur)
    for _ in range(max_step):

        i_next, j_next, reward = grid1.transition(i_cur, j_cur, action)

        visit_count[i_cur][j_cur][action] += 1
        alpha = grid1.fixed_lr

        if (i_next, j_next) == grid1.target[0]:
            td_target = reward
            td_error = td_target - grid1.action_value[i_cur][j_cur][action]
            grid1.action_value[i_cur][j_cur][action] += alpha * td_error
            break

        next_action = grid1.epsilon_greedy(i_next, j_next)

        def action_value_expectation(i_next, j_next):
            greedy_action = torch.argmax(grid1.action_value[i_next][j_next]).item()
            E_action_value = 0.0
            for a in grid1.action_keys:
                if a == greedy_action:
                    factor = 1 - grid1.epsilon + grid1.epsilon / len(grid1.action_keys)
                else:
                    factor = grid1.epsilon / len(grid1.action_keys)
                E_action_value += grid1.action_value[i_next][j_next][a] * factor
            return E_action_value

        td_target = reward + grid1.gamma * action_value_expectation(i_next, j_next)

        td_error = td_target - grid1.action_value[i_cur][j_cur][action]

        grid1.action_value[i_cur][j_cur][action] += alpha * td_error

        i_cur, j_cur = i_next, j_next
        action = next_action

    grid1.policy = torch.argmax(grid1.action_value, dim=-1)


def n_step_sarsa(grid1, visit_count, sliding_window):
    max_step = 100
    queue = deque()

    i_cur, j_cur = grid1.start[0]
    action_cur = grid1.epsilon_greedy(i_cur, j_cur)

    terminal = False

    for _ in range(sliding_window):
        i_next, j_next, reward = grid1.transition(i_cur, j_cur, action_cur)
        queue.append((i_cur, j_cur, action_cur, reward))
        visit_count[i_cur][j_cur][action_cur] += 1

        if (i_next, j_next) == grid1.target[0]:
            terminal = True
            break

        next_action = grid1.epsilon_greedy(i_next, j_next)
        i_cur, j_cur, action_cur = i_next, j_next, next_action

    for _ in range(max_step):

        if len(queue) == 0:
            break
        i_modified, j_modified, action_modified, _ = queue[0]
        td_target = 0.0

        for k in range(len(queue)):
            reward_k = queue[k][3]
            td_target += (grid1.gamma ** k) * reward_k

        if (not terminal) and len(queue) == sliding_window:
            td_target += (grid1.gamma ** sliding_window) * grid1.action_value[i_cur][j_cur][action_cur]

        alpha = grid1.fixed_lr

        td_error = td_target - grid1.action_value[i_modified][j_modified][action_modified]

        grid1.action_value[i_modified][j_modified][action_modified] += alpha * td_error

        queue.popleft()

        if terminal:
            continue

        i_next, j_next, reward = grid1.transition(i_cur, j_cur, action_cur)

        queue.append((i_cur, j_cur, action_cur, reward))
        visit_count[i_cur][j_cur][action_cur] += 1

        if (i_next, j_next) == grid1.target[0]:
            terminal = True
            continue

        next_action = grid1.epsilon_greedy(i_next, j_next)
        i_cur, j_cur, action_cur = i_next, j_next, next_action

    grid1.policy = torch.argmax(grid1.action_value, dim=-1)


def q_learning(grid1, visit_count, fixed_policy):
    max_step = 100
    i_cur, j_cur = grid1.start[0]

    for _ in range(max_step):

        action = grid1.epsilon_greedy_fixed_policy(i_cur, j_cur, fixed_policy)

        i_next, j_next, reward = grid1.transition(i_cur, j_cur, action)

        visit_count[i_cur][j_cur][action] += 1
        alpha = grid1.fixed_lr

        if (i_next, j_next) == grid1.target[0]:
            td_target = reward
        else:
            td_target = reward + grid1.gamma * torch.max(grid1.action_value[i_next][j_next])

        td_error = td_target - grid1.action_value[i_cur][j_cur][action]
        grid1.action_value[i_cur][j_cur][action] += alpha * td_error

        if (i_next, j_next) == grid1.target[0]:
            break

        i_cur, j_cur = i_next, j_next

    grid1.policy = torch.argmax(grid1.action_value, dim=-1)


def TD_linear(grid1, visit_count):
    TD(grid1, visit_count)


def function_value(grid1):

    v_hat = 0.0
    return v_hat
