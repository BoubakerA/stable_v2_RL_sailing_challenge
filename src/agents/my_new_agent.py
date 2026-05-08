import torch
import numpy as np
from copy import deepcopy
from src.agents.base_agent import BaseAgent
from src.utils.network import NN

class DeepQLearningAgent(BaseAgent):
    """A simple Deep Q-learning agent for the sailing environment using only local information."""
    
    def __init__(self, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.1,
                batch_size=10, input_size=49158, output_size=9, n_iterations=100):
        super().__init__()
        self.np_random = np.random.default_rng()
        
        # Learning parameters
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.model = NN(n_iterations=1,
            input_size=input_size,
            hidden_size=24,
            output_size=output_size,
            alpha=0.0001,
            batch_size=batch_size,
            seed=0)
        
        # if False:
            # self.load("/home/onyxia/work/stable_v2_RL_sailing_challenge/src/model_checkpoints.pt")
        
        self.old_model = deepcopy(self.model)
    
    def update_model(self,):
        self.old_model = deepcopy(self.model)
        self.old_model.model.eval()
        print(f"#"*20 + " target model updated "+"#"*20)

    def act(self, observation):
        """Choose an action using epsilon-greedy policy."""
        return self.pi(observation)
    
    def learn(self, data):
        Xb = data[:, :len(s)+1]

        next_states = data[:, len(s) + 3:]  # s'
        rewards = data[:, len(s) + 1]       # r
        terminals = data[:, len(s) + 2]     # term

        Qmax = np.max(deepql_agent.old_model.predict(next_states), axis=1)
        Yb = rewards + gamma * (1 - terminals) * Qmax
        self.model.fit(Xb, Yb)

    def pi(self, s):
        q = self.old_model.predict(s.reshape(1,-1))
        return int(np.argmax(q, axis=1)[0])

    def reset(self):
        """Reset the agent for a new episode."""
        # Nothing to reset for Q-learning agent
        pass
        
    def seed(self, seed=None):
        """Set the random seed."""
        self.np_random = np.random.default_rng(seed)
        
    def save(self, path):
        """Save the trained model"""
        torch.save(self.model.model.state_dict(), path)

    def load(self, path):
        """Load the trained model"""
        self.model.model.load_state_dict(torch.load(path, weights_only=True))
        self.model.model.eval()



if __name__ == "__main__":
    import IPython
    from tqdm import tqdm
    from copy import deepcopy
    from src.utils.network import NN
    from src.env_sailing import SailingEnv
    from src.wind_scenarios import get_wind_scenario

    capacity = 1000
    batch_size = 80
    eps = 0.5
    C = 400
    gamma = 0.9
    n_iterations = 300_000
    seed = 42

    env = SailingEnv(**get_wind_scenario('training_1'))
    s0, info = env.reset(seed=seed)
    s = s0.copy()
    n_actions = env.action_space.n
    goal = env.goal_position.copy()
    prev_dist = np.linalg.norm(info['position'] - goal)

    deepql_agent = DeepQLearningAgent(batch_size=batch_size, n_iterations=4)
    buffer = np.zeros((capacity, len(s) * 2 + 3))

    total_reward = 0.0
    total_reshaped_reward = 0.0

    a = np.random.randint(n_actions)
    for t in tqdm(range(n_iterations)):
        # print(f"action ============> : {a}")
        s2, r, term, trunc, info = env.step(a)
        curr_dist = np.linalg.norm(info['position'] - goal)
        shaped_reward = r + (prev_dist - curr_dist) * 0.1
        if info.get('is_stuck', False):
            shaped_reward = -10.0
        # print(f"distances:  {prev_dist - curr_dist}")
        buffer[t % capacity, :] = np.array(s.copy().tolist() + [a, shaped_reward, term] + s2.copy().tolist())
        if term or trunc:
            if term:
                print(f"============== position ==================== : {info['position']}")
                print(f"============== shaped_reward ==================== : {shaped_reward}")
            s, _ = env.reset(seed=seed)
            total_reward = 0.0
        else:
            s = s2.copy()
        I = np.random.randint(min(t+1, capacity), size=batch_size)
        data = buffer[I]
        prev_dist = curr_dist
        deepql_agent.learn(data)
        total_reward+= r
        total_reshaped_reward+=shaped_reward

        if np.random.rand() < eps:
            a = np.random.randint(n_actions)
        else:
            a = deepql_agent.pi(s)

        if t % C == 0:
            deepql_agent.update_model()
            print(f"total_reshaped_reward: {total_reshaped_reward}")
        
        # if t % C == 0:
        

    deepql_agent.save("model_checkpoints.pt")
    print(f"Reward={total_reward}, Position={info['position']}, Goal reached={term}")
    print(f"Total_reshaped_reward={total_reshaped_reward}")