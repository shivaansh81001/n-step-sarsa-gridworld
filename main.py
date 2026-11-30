import numpy as np 
import matplotlib.pyplot as plt 


class environment:
    def __init__(self):
        self.qvals = np.zeros((6,9), dtype=np.float64)
        #print(self.qvals)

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