import numpy as np
from src.agents.base_agent import BaseAgent

class DeepQLearningAgent(BaseAgent):
    """A simple Q-learning agent for the sailing environment using only local information."""
    
    def __init__(self, model, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.1):
        super().__init__()
        self.np_random = np.random.default_rng()
        
        # Learning parameters
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.model = model   
        self.old_model = deepcopy(model)
    
    def update_model(self,):
        self.old_model = deepcopy(self.model)

    def act(self, observation):
        """Choose an action using epsilon-greedy policy."""
        # Discretize the state
        state = self.discretize_state(observation)
        
        # Epsilon-greedy action selection
        if self.np_random.random() < self.exploration_rate:
            # Explore: choose a random action
            return self.np_random.integers(0, 9)
        else:
            # Exploit: choose the best action according to Q-table
            if state not in self.q_table:
                # If state not in Q-table, initialize it
                self.q_table[state] =  np.zeros(9)
            
            # Return action with highest Q-value
            return np.argmax(self.q_table[state])
    
    def learn(self, data):
        Xb = data[:, :len(s) + 1]
        Yb = data[:, len(s) + 1]
        
        # # Make a step
        # if Qmax is None:
        #     model.partial_fit(Xb, Yb)

        Qmax = np.max(
            [
                deepql_agent.old_model.predict(np.column_stack([
                            data[:, len(s) + 3:],
                            np.ones(len(data)).reshape(-1, 1) * a
                            ]))
                for a in range(n_actions)
            ],axis=0)
        Yb = data[:, len(s) + 1] + gamma * (1 - data[:, len(s) + 2]) * Qmax

        self.model.fit(Xb, Yb)

    def pi(self, s):
        n_actions=9
        q = [self.old_model.predict(np.array(s.tolist() + [a]).reshape(1, -1))[0]
                for a in range(n_actions)]
        return np.argmax(q)

    def reset(self):
        """Reset the agent for a new episode."""
        # Nothing to reset for Q-learning agent
        pass
        
    def seed(self, seed=None):
        """Set the random seed."""
        self.np_random = np.random.default_rng(seed)
        
    # def save(self, path):
    #     """Save the Q-table to a file."""
    #     import pickle
    #     with open(path, 'wb') as f:
    #         pickle.dump(self.q_table, f)
            
    # def load(self, path):
    #     """Load the Q-table from a file."""
    #     import pickle
    #     with open(path, 'rb') as f:
    #         self.q_table = pickle.load(f)


if __name__ == "__main__":
    import IPython
    from copy import deepcopy
    from tqdm import tqdm
    from src.env_sailing import SailingEnv
    from src.utils.network import NN

    capacity = 200
    batch_size = 20
    eps = 0.5
    C = 20
    gamma = 0.9
    n_iterations = 1000

    Qmax = None
    env = SailingEnv()
    s0, _ = env.reset()
    s = s0.copy()
    n_actions = env.action_space.n

    goal = env.goal_position.copy()
    observation, info = env.reset(seed=42)
    prev_dist = np.linalg.norm(info['position'] - goal)
    
    model = NN(n_iterations=8,
           input_size=len(s0),
           hidden_size=24,
           output_size=env.action_space.n,
           alpha=0.001,
           batch_size=2,
           seed=0)

    deepql_agent = DeepQLearningAgent(model)
    buffer = np.zeros((capacity, len(s) * 2 + 3))

    total_reward = 0.0
    total_reshaped_reward = 0.0

    for t in tqdm(range(n_iterations)):
        if np.random.rand() < eps:
            a = np.random.randint(n_actions)
        else:
            a = deepql_agent.pi(s)
    
        s2, r, term, trunc, info = env.step(a)
        curr_dist = np.linalg.norm(info['position'] - goal)
        shaped_reward = r + (prev_dist - curr_dist) * 0.1
        buffer[t % capacity, :] = np.array(s.copy().tolist() + [a, shaped_reward, term] + s2.copy().tolist())
        if term or trunc:
            s, _ = env.reset()
        else:
            s = s2.copy()
        I = np.random.randint(min(t+1, capacity), size=batch_size)
        data = buffer[I]
        prev_dist = curr_dist
        if t % C == 0:
            deepql_agent.update_model()
        
        deepql_agent.learn(data)
        total_reward+= r
        total_reshaped_reward+=shaped_reward
        if t % C == 0:
            print(f"total_reshaped_reward: {total_reshaped_reward}")

        if term or trunc:
            break
    print(f"Reward={total_reward}, Position={info['position']}, Goal reached={term}")
    print(f"Total_reshaped_reward={total_reshaped_reward}")