import numpy as np 
import matplotlib.pyplot as plt 


class environment:
    def __init__(self):
        self.qvals = np.zeros((6, 9, 4), dtype=np.float64)
        #print(self.qvals)
        self.start = (2,0)
        self.goal = (0,8)
        self.walls =[(slice(1, 4), 2), (4, 5), (slice(0, 3), 7)]
        self.curr_state = self.start

    def get_reward(self):
        '''gives r based on state'''
        if self.curr_state == self.goal:
            return 1
        else:
            return 0

    def get_curr_state(self):
        return self.curr_state
    
    def make_legal_move(self, curr_pos, action):
        '''makes a legal move if possible , if not stays in the same state, returns a corresponding reeward'''
        #print(curr_pos, action)

        new_x= curr_pos[0]+action[0]
        new_y = curr_pos[1]+action[1]

        if ((new_x < 0 or new_x >= 6) or (new_y<0 or new_y>=9)):
            self.curr_state = curr_pos
        else:
            self.curr_state = (new_x,new_y)

        for wall in self.walls:
            if isinstance(wall[0], slice):
                if new_x in range(wall[0].start, wall[0].stop) and new_y == wall[1]:
                    self.curr_state = curr_pos
            else:
                if (new_x, new_y) == wall:
                    self.curr_state = curr_pos

        r = self.get_reward()
        return self.curr_state, r


    def run_reset(self):
        self.qvals[:] = 0

    def reset(self):
        self.curr_state = self.start

    def is_terminal(self, state):
        '''returns true if next state is terminal'''
        if state == self.goal:
            return True

    def display_maze(self):
        wall_mask = np.zeros((6, 9), dtype=bool)

        for obstruction in self.walls:
            wall_mask[obstruction] = True

        for i in range(6):
            for j in range(9):
                if wall_mask[i, j]:
                    cell = "||||"

                elif (i,j) == self.start:
                    cell = "S"

                elif (i,j) ==self.goal:
                    cell = "G"
                else:
                    cell = f"{np.max(self.qvals[i, j]):6.2f}"

                print(f"{cell:>8}", end="")
            print()




class Agent:
    def __init__(self, env):
        self.action = None 
        self.env = env
        self.actions=[(-1,0),(1,0),(0,-1),(0,1)] #upd,dow, left,right
        self.epsilon= 0.1
        self.num_actions = len(self.actions)

    def set_eps(self,epsilon):
        self.epsilon = epsilon

    def select_action(self,state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        
        q_values = self.env.qvals[state]
        max_value = np.max(q_values)
        best_actions = np.where(q_values == max_value)[0]


        return np.random.choice(best_actions)

    def get_actions(self):
        return self.actions

def agent_control(env, agent, n , alpha, gamma, epsilon, RUNS= 5, EPISODES = 200):
    agent.set_eps(epsilon)

    EPISODES = 30
    RUNS = 100

    episode_steps = np.zeros((RUNS, EPISODES))

    for run in range(RUNS):
        np.random.seed(run)
        env.run_reset()
        for episode in range(EPISODES):
            env.reset()
            states = [env.get_curr_state()]
            actions = [agent.select_action(states[0])]
            rewards = [0]

            T, t = float('inf'), 0 
            while True:
                if t<T:
                    action_index =actions[t]
                    action=agent.actions[action_index]
                    s_p,r=env.make_legal_move(states[t], action)
                    states.append(s_p), rewards.append(r)
                    if env.is_terminal(s_p):
                        T= t+1
                    else:
                        next_action = agent.select_action(s_p)
                        actions.append(next_action)
                tau = t-n+1
                if tau>=0:
                    G = 0 
                    for i in range(tau+1, min(tau+n,T)+1):
                        G+=((gamma**(i-tau-1))*rewards[i])
                    if tau+n<T:
                        G+= ((gamma ** n) * env.qvals[states[tau+n]][actions[tau+n]])
                    s = states[tau]
                    a = actions[tau]
                    env.qvals[s][a]+= alpha * (G-env.qvals[s][a])
                if tau == T-1:
                    break
                t+=1

            
            episode_steps[run,episode] = T

    avg_steps = np.mean(episode_steps,axis=0)   

    return avg_steps    

    

def main():

    env = environment()
    agent = Agent(env)

    # ---------------------------------
    # FIXED PARAMETERS
    # ---------------------------------

    DEFAULT_GAMMA = 0.95
    DEFAULT_ALPHA = 0.1
    DEFAULT_EPSILON = 0.1

    fixed_n = [1, 5, 50, 200]
    search_n = [1, 5, 50, 200]

    # ---------------------------------
    # GRID SEARCH PARAMETERS
    # ---------------------------------

    gamma_values = np.round(np.arange(0.19, 1.01, 0.19), 2)
    alpha_values = [0.1, 0.5, 0.9]
    epsilon_values = [0.01, 0.1, 0.25]

    GRID_RUNS = 50
    GRID_EPISODES = 200
    EVAL_EPISODES = 50

    fixed_params = {}
    best_params = {}
    best_scores = {}

    for n in fixed_n:
        fixed_params[n] = {
            'gamma': DEFAULT_GAMMA,
            'alpha': DEFAULT_ALPHA,
            'epsilon': DEFAULT_EPSILON
        }

    # ---------------------------------
    # GRID SEARCH
    # ---------------------------------

    total_combinations = (
        len(search_n) *
        len(gamma_values) *
        len(alpha_values) *
        len(epsilon_values)
    )

    count = 0

    for n in search_n:

        best_scores[n] = float('inf')
        best_params[n] = None

        for gamma in gamma_values:
            for alpha in alpha_values:
                for epsilon in epsilon_values:

                    count += 1

                    np.random.seed(655)

                    avg_steps = agent_control(
                        env,
                        agent,
                        n,
                        alpha,
                        gamma,
                        epsilon,
                        RUNS=GRID_RUNS,
                        EPISODES=GRID_EPISODES
                    )

                    score = np.mean(avg_steps)

                    if score < best_scores[n]:

                        best_scores[n] = score

                        best_params[n] = {
                            'gamma': gamma,
                            'alpha': alpha,
                            'epsilon': epsilon
                        }

                    print(
                        f"{count}/{total_combinations} | "
                        f"n={n}, gamma={gamma}, "
                        f"alpha={alpha}, epsilon={epsilon} | "
                        f"Score={score:.2f}"
                    )

    # ---------------------------------
    # PRINT OPTIMIZED PARAMETERS
    # ---------------------------------

    print("\n========== BEST HYPERPARAMETERS ==========")

    for n in search_n:

        print(f"\nn = {n}")

        for param, value in best_params[n].items():
            print(f"{param}: {value}")

        print(f"Grid search score: {best_scores[n]:.2f}")

    # ---------------------------------
    # FINAL EVALUATION
    # ---------------------------------

    FINAL_RUNS = 100
    FINAL_EPISODES = 500

    final_scores = {}

    # Unique n values
    n_values = sorted(set(fixed_n + search_n))

    colors = {
        n: f"C{i}" for i, n in enumerate(n_values)
    }

    plt.figure(figsize=(12, 7))

    # ---------------------------------
    # PLOT FIXED AND OPTIMIZED CURVES
    # ---------------------------------

    configurations = [
        ('Fixed', fixed_n, fixed_params, '--'),
        ('Optimized', search_n, best_params, '-')
    ]

    for method, n_list, param_dict, linestyle in configurations:

        for n in n_list:

            params = param_dict[n]

            np.random.seed(655)

            curve = agent_control(
                env,
                agent,
                n,
                params['alpha'],
                params['gamma'],
                params['epsilon'],
                RUNS=FINAL_RUNS,
                EPISODES=FINAL_EPISODES
            )

            final_scores[(n, method)] = {
                'overall': np.mean(curve),
            }

            plt.plot(
                np.arange(1, len(curve) + 1),
                curve,
                color=colors[n],
                linewidth=2,
                linestyle=linestyle,
                label=(
                    f"n={n} ({method}), "
                    f"γ={params['gamma']}, "
                    f"α={params['alpha']}, "
                    f"ε={params['epsilon']}"
                )
            )

    # ---------------------------------
    # PLOT
    # ---------------------------------

    plt.xlabel("Episode")
    plt.ylabel("Average Steps per Episode")
    plt.title("n-step SARSA: Fixed vs Optimized Parameters")

    plt.legend()
    plt.xlim(left=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # ---------------------------------
    # PRINT FINAL RESULTS
    # ---------------------------------

    print("\n========== FINAL EVALUATION ==========")

    for n in n_values:

        for method in ['Fixed', 'Optimized']:

            if (n, method) not in final_scores:
                continue

            scores = final_scores[(n, method)]

            print(
                f"n={n:3} | "
                f"{method:9} | "
                f"Overall average: {scores['overall']:.2f} | "
                
            )


if __name__ == '__main__':
    main()