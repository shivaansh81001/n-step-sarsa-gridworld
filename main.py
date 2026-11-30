import numpy as np 
import matplotlib.pyplot as plt 


class environment:
    def __init__(self):
        self.qvals = np.zeros((6,9), dtype=np.float64)
        #print(self.qvals)
        self.start = (2,0)
        self.goal = (0,8)
        self.walls = [[1:4,2], (4,5), (0:3,8)]
        self.curr = self.start

    def display_maze(self):
        for i in range(6):
            for j in range(9):
                print(f'{self.qvals[i][j]}     ',end='')
            print('\n')

    def is_legal_move(self, action):
        pass

def main():
    env = environment()
    env.display_maze()


if __name__ == '__main__':
    main()