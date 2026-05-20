import argparse
import os

import torch

from Reinforcement_learning_gridworld import GridWorld


METHOD_LIST = [
    "value iteration",
    "policy iteration",
    "MC basic",
    "MC exploring starts",
    "MC epsilon greedy",
    "TD basic",
    "Kinds of Sarsa method",
    "Q learning",
    "TD linear value iteration",
]


def build_default_grid(filename="input_params.txt"):
    grid1 = GridWorld()

    if os.path.exists(filename):
        grid1.init_parameter(filename)
    else:
        grid1 = GridWorld(row=5, col=5, b_r=-1, f_r=-10, t_r=1,
                          n_r=-0.001, gamma=0.9, fixed_lr=0.1, epsilon=0.1)

    grid1.forbidden_definition([
        (1, 1), (1, 2), (2, 2),
        (3, 1), (3, 3), (4, 1)
    ])

    grid1.target_definition([(3, 2)])
    grid1.start_definition([(0, 0)])
    grid1.stay_reward_init()
    return grid1


def run_algorithm(grid1, method, loop_time=1000, render=False, wait_click=False):
    diff_criterion = 1e-6

    if render:
        import matplotlib.pyplot as plt

        plt.ion()
        grid1.render(step="initial random policy", wait_click=wait_click)

    if method == "value iteration":

        for step in range(loop_time):
            old_value = grid1.value.clone()

            grid1.PI()
            grid1.VU()

            diff = torch.max(torch.abs(grid1.value - old_value)).item()

            if step % 100 == 0:
                print("value iteration step:", step, "diff:", diff)
                if render:
                    grid1.render(step=step, wait_click=wait_click)

            if diff < diff_criterion:
                print("value iteration converged at step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)
                break

    elif method == "policy iteration":

        for step in range(loop_time):
            old_policy = grid1.policy.clone()

            grid1.PE()
            grid1.PI()

            if step % 100 == 0:
                print("policy iteration step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)

            if torch.equal(old_policy, grid1.policy):
                print("policy iteration converged at step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)
                break

    elif method == "MC basic":

        for step in range(loop_time):
            old_policy = grid1.policy.clone()

            grid1.MC_basic()
            grid1.PI()

            if step % 100 == 0:
                print("MC basic step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)

            if torch.equal(old_policy, grid1.policy):
                print("MC basic converged at step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)
                break

    elif method == "MC exploring starts":
        for step in range(loop_time):
            grid1.MC_exploring_states()
            if step % 100 == 0:
                print("MC exploring starts step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)

        print("MC exploring starts finished at fixed step:", step)
        if render:
            grid1.render(step=step, wait_click=wait_click)

    elif method == "MC epsilon greedy":

        grid1.MC_epsilon_greedy(num_episodes=loop_time)

        print("MC epsilon-greedy finished")
        if render:
            grid1.render(step="final", wait_click=wait_click)

    elif method == "TD basic":
        visit_count = torch.zeros_like(grid1.policy, dtype=torch.float)
        for step in range(loop_time):
            old_policy = grid1.policy.clone()

            for _ in range(50):
                grid1.TD(visit_count)

            grid1.PI()

            if step % 100 == 0:
                print("TD basic step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)

            if torch.equal(old_policy, grid1.policy):
                print("TD basic converged at step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)
                break

    elif method == "Kinds of Sarsa method":
        visit_count = torch.zeros_like(grid1.action_value)

        for step in range(loop_time):

            old_policy = grid1.policy.clone()

            grid1.sarsa(visit_count)
            # grid1.expected_sarsa(visit_count)
            # grid1.n_step_sarsa(visit_count, sliding_window=1)

            if step % 100 == 0:
                print("sarsa step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)

                if torch.equal(old_policy, grid1.policy):
                    print("policy iteration converged at step:", step)
                    if render:
                        grid1.render(step=step, wait_click=wait_click)
                    break

    elif method == "Q learning":
        visit_count = torch.zeros_like(grid1.action_value)
        fixed_policy = grid1.policy.clone()
        for step in range(loop_time):

            grid1.q_learning(visit_count, fixed_policy)

            if step % 100 == 0:
                print("Q learning:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)

    elif method == "TD linear value iteration":

        visit_count = torch.zeros_like(grid1.policy, dtype=torch.float)
        for step in range(loop_time):
            old_policy = grid1.policy.clone()

            for _ in range(50):
                grid1.TD_linear(visit_count)

            grid1.PI()

            if step % 100 == 0:
                print("TD linear value iteration step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)

            if torch.equal(old_policy, grid1.policy):
                print("TD linear value iteration converged at step:", step)
                if render:
                    grid1.render(step=step, wait_click=wait_click)
                break

        if render:
            grid1.render_state_value_3d()

    else:
        raise ValueError(f"Unknown method: {method}")

    if render:
        import matplotlib.pyplot as plt

        plt.ioff()
        plt.show()

    return grid1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="value iteration", choices=METHOD_LIST)
    parser.add_argument("--loop-time", type=int, default=1000)
    parser.add_argument("--params", default="input_params.txt")
    parser.add_argument("--no-render", dest="render", action="store_false")
    parser.add_argument("--no-wait-click", dest="wait_click", action="store_false")
    parser.set_defaults(render=True, wait_click=False)
    args = parser.parse_args()

    grid1 = build_default_grid(args.params)
    run_algorithm(
        grid1,
        method=args.method,
        loop_time=args.loop_time,
        render=args.render,
        wait_click=args.wait_click
    )


if __name__ == "__main__":
    main()
