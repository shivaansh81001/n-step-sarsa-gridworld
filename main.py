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
        new_x= curr_pos[0]+action[0]
        new_y = curr_pos[1]+action[1]
        self.curr_state = (new_x,new_y)

        if ((new_x < 0 or new_x >= 6) and (new_y<0 or new_y>=9)):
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
                    cell = f"{self.qvals[i, j]:6.2f}"

                print(f"{cell:>8}", end="")
            print()




class Agent:
    def __init__(self, env):
        self.action = None 
        self.env = env
        
        self.epsilon = 0.1

    def step(self,current_q):
        if np.random.randint() < self.epsilon:
            action = self.rand_generator.randint(self.num_actions)
        else:
            action = self.argmax(current_q)
        self.prev_state = self.env.get_curr_state()
        self.prev_action = action
        return action
        return 


    def argmax(self, q_values):
        top = float("-inf")
        ties = []

        for i in range(len(q_values)):
            if q_values[i] > top:
                top = q_values[i]
                ties = []

            if q_values[i] == top:
                ties.append(i)

        return np.random.choice(ties)


def agent_control(env, agent, n , alpha):

    gamma = 1
    q_values = np.zeros((num_states, 4))

    errors = np.zeros((100, 10))
    for run in range(100):
        env.run_reset()
        for episode in range(10):
            env.reset()
            states = [env.get_curr()]
            actions = [agent.get_action()]
            rewards = [0]
            action = agent.get_action()

            T, t = float('inf'), 0 
            while True:
                if t<T:
                    action = agent.get_action()
                    s_p, r = env.make_legal_move(action)
                    states.append(s_p), rewards.append(r)
                    if env.is_terminal(s_p):
                        T= t+1
                    else:
                        actions.append(action.next_a)
                tau = t-n+1
                if tau>=0:
                    G = 0 
                    for i in range(tau+1, min(tau+n,T)+1):
                        G+=((gamma**(i-tau-1))*rewards[i])
                    if tau+n<T:
                        G+=env.vals[states[tau+n]]
                    s = states[tau]
                    env.qvals[s]+=alpha * (G-env.vals[s])
                if tau == T-1:
                    break
                t+=1

            
            errors[run, episode] = np.sqrt(np.mean((env.vals[1:-1] - true_vals[1:-1]) ** 2) )
    avg_err= np.mean(errors,axis=0)    

    return avg_err    

    
def main():
    env = environment()
    env.display_maze()


if __name__ == '__main__':
    main()