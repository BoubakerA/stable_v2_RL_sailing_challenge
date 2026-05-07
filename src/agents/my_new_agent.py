import numpy as np
from src.agents.base_agent import BaseAgent

class FittedQLearningAgent(BaseAgent):
    """A simple Q-learning agent for the sailing environment using only local information."""
    
    def __init__(self, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.1):
        super().__init__()
        self.np_random = np.random.default_rng()
        
        # Learning parameters
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        
        # State discretization parameters
        self.position_bins = 8     # Discretize the grid into 64x64
        self.velocity_bins = 4     # Discretize velocity into 4 bins
        self.wind_bins = 8         # Discretize wind directions into 8 bins
        
        # Initialize Q-table
        # State space: position_x, position_y, velocity_direction, wind_direction
        # Action space: 9 possible actions
        self.q_table = {}
        
    def discretize_state(self, observation):
        """Convert continuous observation to discrete state for Q-table lookup."""
        # Extract position, velocity and wind from observation
        x, y = observation[0], observation[1]
        vx, vy = observation[2], observation[3]
        wx, wy = observation[4], observation[5]
        
        # Discretize position (assume 128x128 grid)
        grid_size = 128
        x_bin = min(int(x / grid_size * self.position_bins), self.position_bins - 1)
        y_bin = min(int(y / grid_size * self.position_bins), self.position_bins - 1)
        
        # Discretize velocity direction (ignoring magnitude for simplicity)
        v_magnitude = np.sqrt(vx**2 + vy**2)
        if v_magnitude < 0.1:  # If velocity is very small, consider it as a separate bin
            v_bin = 0
        else:
            v_direction = np.arctan2(vy, vx)  # Range: [-pi, pi]
            v_bin = int(((v_direction + np.pi) / (2 * np.pi) * (self.velocity_bins-1)) + 1) % self.velocity_bins
        
        # Discretize wind direction
        wind_direction = np.arctan2(wy, wx)  # Range: [-pi, pi]
        wind_bin = int(((wind_direction + np.pi) / (2 * np.pi) * self.wind_bins)) % self.wind_bins
        
        # Return discrete state tuple
        return (x_bin, y_bin, v_bin, wind_bin)
        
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
    
    def learn(self, state, action, reward, next_state):
        """Update Q-table based on observed transition."""
        # Initialize Q-values if states not in table
        if state not in self.q_table:
            self.q_table[state] = np.zeros(9)
        if next_state not in self.q_table:
            self.q_table[next_state] = np.zeros(9)
        
        # Q-learning update
        best_next_action = np.argmax(self.q_table[next_state])
        td_target = reward + self.discount_factor * self.q_table[next_state][best_next_action]
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.learning_rate * td_error
    
    def reset(self):
        """Reset the agent for a new episode."""
        # Nothing to reset for Q-learning agent
        pass
        
    def seed(self, seed=None):
        """Set the random seed."""
        self.np_random = np.random.default_rng(seed)
        
    def save(self, path):
        """Save the Q-table to a file."""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self.q_table, f)
            
    def load(self, path):
        """Load the Q-table from a file."""
        import pickle
        with open(path, 'rb') as f:
            self.q_table = pickle.load(f)

def collect_dataset(env, pi, n, seed=42):
    """
    Collect a dataset of the form $(s_i, a_i, r_{a_i}(s_i), s'_i)_{i=1}^n$
    by running a policy that chooses its action uniformly at random

    Parameters
    ---------
    env: Environment
    pi: function from states to actions
        Policy. You call pi(s) to obtain an action sampled from pi
    n: int
        Number of samples to collect

    Return
    -----
    data: np array of size (n, 2(state dimension) + (action dimension) + 2)
        data collected by the random policy
        the first 4 columns are the states s_i,
        the 5th, 6th and 7th columns contain the actions a_i,
        rewards r_{a_i}(s_i) and whether the step is a termination step
        and the columns 8th-12th columns contain the states s'_i
    """
    data = []
    s0, info = env.reset(seed=seed)
    goal = env.goal_position.copy()
    prev_dist = np.linalg.norm(info['position'] - goal)

    s = s0.copy()
    # n_actions = env.action_space.n
    for i in range(n):
        a = pi(s)
        s2, r, term, trunc, info = env.step(a)
        curr_dist = np.linalg.norm(info['position'] - goal)
        shaped_reward = r + (prev_dist - curr_dist) * 0.1
        data.append(s.copy().tolist() + [a, shaped_reward, term] + s2.copy().tolist())
        if term or trunc:
            s, _ = env.reset()
        else:
            s = s2.copy()
    return np.array(data)


def pi_uniform(n_actions):
    def func(s):
        return np.random.randint(0, n_actions)
    return func

if __name__ == "__main__":
    import IPython
    from tqdm import tqdm
    from src.env_sailing import SailingEnv
    from sklearn.ensemble import RandomForestRegressor

    gamma = 0.9
    n_iterations = 100
    model = RandomForestRegressor()


    # Create a simple environment
    env = SailingEnv()
    n_actions = env.action_space.n
    
    observation, _ = env.reset(seed=42)
    
    pi = pi_uniform(n_actions=env.action_space.n)
    d_s = len(observation)

    data = collect_dataset(env, pi, n=100)
    n = len(data)
    X = data[:, :d_s + 1]
    Y = data[:, d_s + 1]
    term = data[:, d_s + 2]
    model.fit(X, Y)
    IPython.embed()

    for k in tqdm(range(200)):
        Qmax = np.max(
            [
                model.predict(np.column_stack([
                            data[:, d_s + 3:],
                            np.ones(n).reshape(-1, 1) * a
                            ]))
                for a in range(n_actions)
            ],axis=0)
        
        Y = data[:, d_s + 1] + gamma * (1 - term) * Qmax
        print(((Y - model.predict(X))**2).mean())
        model.fit(X, Y)

    # # def pi(s):
    # #     q = [model.predict(np.array(s.tolist() + [a]).reshape(1, -1))[0]
    # #     for a in range(n_actions)]
    # #     return np.argmax(q)

    # # return pi
