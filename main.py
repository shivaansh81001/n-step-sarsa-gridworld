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

    def select_action(self,state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        
        q_values = self.env.qvals[state]
        max_value = np.max(q_values)
        best_actions = np.where(q_values == max_value)[0]


        return np.random.choice(best_actions)

    def get_actions(self):
        return self.actions

def agent_control(env, agent, n , alpha):

    GAMMA = 0.95
    EPISODES = 30
    RUNS = 100

    episode_steps = np.zeros((RUNS, EPISODES))

    for run in range(RUNS):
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
                        G+=((GAMMA**(i-tau-1))*rewards[i])
                    if tau+n<T:
                        G+= ((GAMMA ** n) * env.qvals[states[tau+n]][actions[tau+n]])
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
    N = 50
    ALPHA = 0.1
    avg_steps = agent_control(env, agent, N, ALPHA)
    plt.plot(avg_steps)
    plt.xlabel("Episode")
    plt.ylabel("Average Steps per Episode")
    plt.title(f"{N}-step SARSA (alpha={ALPHA})")
    plt.grid(True)
    plt.show()
    env.display_maze()

if __name__ == '__main__':
    main()
