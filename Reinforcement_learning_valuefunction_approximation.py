from Reinforcement_learning_main import build_default_grid, run_algorithm


grid1 = build_default_grid("input_params.txt")

plt_render = True
loop_time = 1000

# method = "TD basic"
# method = "Kinds of Sarsa method"
method = "TD linear value iteration"

run_algorithm(
    grid1,
    method=method,
    loop_time=loop_time,
    render=plt_render,
    wait_click=True
)
