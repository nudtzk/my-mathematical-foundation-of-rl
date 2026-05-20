import os
import random

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch


class GridWorld:

    def __init__(self, row=None, col=None, b_r=None, f_r=None, t_r=None, n_r=None,
                 gamma=None, fixed_lr=0.1, epsilon=0.1):
        self.action_space = {
            1: (0, 1),  # right
            2: (1, 0),  # down
            3: (0, -1),  # left
            4: (-1, 0),  # up
            0: (0, 0)  # stay
        }
        self.action_keys = list(self.action_space.keys())

        self.row = row
        self.col = col
        self.b_r = b_r
        self.f_r = f_r
        self.t_r = t_r
        self.n_r = n_r
        self.gamma = gamma

        self.fixed_lr = fixed_lr
        self.epsilon = epsilon

        self.world = None
        self.value = None
        self.action_value = None
        self.policy = None

        self.start = []
        self.forbidden = []
        self.target = []
        self.normal = []

        if row is not None:
            self.reset_world()

    def reset_world(self):
        # 0 normal, 1 forbidden, 2 target, 3 start
        self.world = torch.zeros(self.row, self.col)
        self.value = torch.zeros(self.row, self.col)
        self.action_value = torch.zeros(self.row, self.col, len(self.action_space))

        self.policy = torch.empty((self.row, self.col), dtype=torch.long)
        for i in range(self.row):
            for j in range(self.col):
                self.policy[i][j] = random.choice(self.action_keys)

    def init_parameter(self, filename):
        params = {}

        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line or line.startswith("#"):
                    continue

                key, value = line.split("=")
                key = key.strip()
                value = value.strip()

                params[key] = value

        self.row = int(params["row"])
        self.col = int(params["col"])
        self.b_r = float(params["b_r"])
        self.f_r = float(params["f_r"])
        self.t_r = float(params["t_r"])
        self.n_r = float(params["n_r"])
        self.gamma = float(params["gamma"])
        self.fixed_lr = float(params.get("fixed_lr", self.fixed_lr))
        self.epsilon = float(params.get("epsilon", self.epsilon))

        self.reset_world()

    def start_definition(self, start_list):
        self.start = start_list
        for x, y in start_list:
            self.world[x][y] = 3

    def forbidden_definition(self, forbidden_list):
        self.forbidden = forbidden_list

        for x, y in forbidden_list:
            self.world[x][y] = 1

        print("forbidden area is", forbidden_list)

    def forbidden_definiton(self, forbidden_list):
        self.forbidden_definition(forbidden_list)

    def target_definition(self, target_list):
        self.target = target_list

        for x, y in target_list:
            self.world[x][y] = 2

        print("target area is", target_list)

    def target_definiton(self, target_list):
        self.target_definition(target_list)

    def stay_reward_init(self):
        self.normal = []
        for x in range(self.row):
            for y in range(self.col):
                if (x, y) not in self.target and (x, y) not in self.forbidden and (x, y) not in self.start:
                    self.normal.append((x, y))

    def epsilon_greedy(self, i, j):
        if random.random() < self.epsilon:
            action = random.choice(self.action_keys)
        else:
            action = torch.argmax(self.action_value[i][j][:], dim=-1).item()
        return action

    def epsilon_greedy_fixed_policy(self, i, j, fixed_policy):

        if random.random() < self.epsilon:
            action = random.choice(self.action_keys)
        else:
            action = fixed_policy[i][j]
        return int(action)

    def transition(self, i, j, action):
        """
        State transition function.

        Input:
            current state: (i, j)
            action: action index

        Output:
            next state: (ni, nj)
            immediate reward: reward

        Note:
            This version keeps your original course-style design:
            - Target is not terminal for DP and MC.
            - Forbidden cells are penalty states, not walls.
            - Boundary collision keeps the agent in the original state.
        """

        di, dj = self.action_space[int(action)]
        ni, nj = i + di, j + dj

        if ni < 0 or ni >= self.row or nj < 0 or nj >= self.col:
            return i, j, self.b_r

        elif (ni, nj) in self.forbidden:
            return ni, nj, self.f_r

        elif (ni, nj) in self.target:
            return ni, nj, self.t_r

        else:
            return ni, nj, self.n_r

    def bellman(self):
        import Reinforcement_learning_algorithm as alg
        alg.bellman(self)

    def bellman_iteration(self):
        import Reinforcement_learning_algorithm as alg
        alg.bellman_iteration(self)

    def PU(self):
        import Reinforcement_learning_algorithm as alg
        alg.PU(self)

    def VU(self):
        import Reinforcement_learning_algorithm as alg
        alg.VU(self)

    def PE(self):
        import Reinforcement_learning_algorithm as alg
        alg.PE(self)

    def PI(self):
        import Reinforcement_learning_algorithm as alg
        alg.PI(self)

    def MC_basic(self):
        import Reinforcement_learning_algorithm as alg
        alg.MC_basic(self)

    def MC_exploring_states(self):
        import Reinforcement_learning_algorithm as alg
        alg.MC_exploring_states(self)

    def MC_epsilon_greedy(self, num_episodes=None, episode_length=None):
        import Reinforcement_learning_algorithm as alg
        alg.MC_epsilon_greedy(self, num_episodes, episode_length)

    def TD(self, visit_count):
        import Reinforcement_learning_algorithm as alg
        alg.TD(self, visit_count)

    def sarsa(self, visit_count):
        import Reinforcement_learning_algorithm as alg
        alg.sarsa(self, visit_count)

    def expected_sarsa(self, visit_count):
        import Reinforcement_learning_algorithm as alg
        alg.expected_sarsa(self, visit_count)

    def n_step_sarsa(self, visit_count, sliding_window):
        import Reinforcement_learning_algorithm as alg
        alg.n_step_sarsa(self, visit_count, sliding_window)

    def q_learning(self, visit_count, fixed_policy):
        import Reinforcement_learning_algorithm as alg
        alg.q_learning(self, visit_count, fixed_policy)

    def TD_linear(self, visit_count):
        import Reinforcement_learning_algorithm as alg
        alg.TD_linear(self, visit_count)

    def render(self, step=None, wait_click=False):
        import matplotlib.pyplot as plt

        plt.clf()

        ax = plt.gca()

        plt.rcParams["font.family"] = "Times New Roman"
        plt.rcParams["mathtext.fontset"] = "stix"

        ax.set_xlim(-0.5, self.col - 0.5)
        ax.set_ylim(self.row - 0.5, -0.5)
        ax.set_aspect("equal")

        ax.set_xticks(range(self.col))
        ax.set_yticks(range(self.row))
        ax.set_xticks([x - 0.5 for x in range(self.col + 1)], minor=True)
        ax.set_yticks([y - 0.5 for y in range(self.row + 1)], minor=True)

        ax.grid(
            which="minor",
            color="#C8C8C8",
            linestyle="-",
            linewidth=0.8,
            alpha=0.8
        )
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="both", labelsize=10, colors="#333333")

        title = "GridWorld"
        if step is not None:
            title += f" | Step = {step}"

        ax.set_title(
            title,
            fontsize=14,
            fontweight="bold",
            color="#222222",
            pad=10
        )

        action_arrow = {
            1: "→",
            2: "↓",
            3: "←",
            4: "↑",
            0: "○"
        }

        start_color = "#66C2A5"
        forbidden_color = "#8DA0CB"
        target_color = "#FC8D62"
        normal_color = "#F7F7F7"

        edge_color = "#FFFFFF"
        normal_text_color = "#222222"

        for i in range(self.row):
            for j in range(self.col):
                cell_type = int(self.world[i][j].item())

                if cell_type == 1:
                    face_color = forbidden_color
                    alpha = 0.90

                elif cell_type == 2:
                    face_color = target_color
                    alpha = 0.95
                elif cell_type == 3:
                    face_color = start_color
                    alpha = 0.95
                else:
                    face_color = normal_color
                    alpha = 1.00

                rect = plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    facecolor=face_color,
                    edgecolor=edge_color,
                    linewidth=1.2,
                    alpha=alpha
                )
                ax.add_patch(rect)

                v = self.value[i][j].item()
                action = int(self.policy[i][j].item())
                arrow = action_arrow.get(action, "?")

                ax.text(
                    j, i - 0.12,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=normal_text_color,
                    fontfamily="Times New Roman"
                )

                ax.text(
                    j, i + 0.18,
                    arrow,
                    ha="center",
                    va="center",
                    fontsize=15,
                    color=normal_text_color,
                    fontfamily="DejaVu Sans"
                )

        plt.pause(0.01)

        if wait_click:
            plt.waitforbuttonpress()

    def render_state_value_3d(self, *state_values, labels=None):
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        if len(state_values) == 0:
            state_values = (self.value,)

        values = []
        for v in state_values:
            if hasattr(v, "detach"):
                v = v.detach().cpu().numpy()
            values.append(np.asarray(v))

        rows, cols = values[0].shape
        X, Y = np.meshgrid(np.arange(cols), np.arange(rows))

        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")

        if labels is None:
            labels = [f"value_{k}" for k in range(len(values))]

        for Z, label in zip(values, labels):
            ax.plot_surface(
                X, Y, Z,
                alpha=0.60,
                edgecolor="black",
                linewidth=0.4,
                antialiased=True
            )

        z_min = min(np.min(v) for v in values)
        z_max = max(np.max(v) for v in values)
        dz = 0.02 * (z_max - z_min + 1e-8)

        Z_ref = values[0]

        def scatter_cells(cells, color, marker, size):
            if len(cells) == 0:
                return

            xs, ys, zs = [], [], []

            for i, j in cells:
                xs.append(j)
                ys.append(i)
                zs.append(Z_ref[i, j] + dz)

            ax.scatter(
                xs, ys, zs,
                c=color,
                marker=marker,
                s=size,
                edgecolors="black",
                linewidths=1.2,
                depthshade=False
            )

        scatter_cells(self.forbidden, color="red", marker="s", size=90)
        scatter_cells(self.target, color="gold", marker="*", size=180)
        scatter_cells(self.start, color="limegreen", marker="o", size=110)

        legend_items = [
            Line2D([0], [0], marker="s", color="w", label="Forbidden",
                   markerfacecolor="red", markeredgecolor="black", markersize=9),
            Line2D([0], [0], marker="*", color="w", label="Target",
                   markerfacecolor="gold", markeredgecolor="black", markersize=13),
            Line2D([0], [0], marker="o", color="w", label="Start",
                   markerfacecolor="limegreen", markeredgecolor="black", markersize=9),
        ]

        ax.legend(handles=legend_items, loc="upper right")

        ax.set_xlabel("j / column")
        ax.set_ylabel("i / row")
        ax.set_zlabel("State Value")
        ax.set_title("State Value Function Comparison")

        plt.tight_layout()
        plt.show()
