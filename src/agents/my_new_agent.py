import torch
import numpy as np
from copy import deepcopy
# from src.agents.base_agent import BaseAgent
# from src.utils.network import NN
from agents.base_agent import BaseAgent
from utils.network import NN

class DeepQLearningAgent(BaseAgent):
    """A simple Deep Q-learning agent for the sailing environment using only local information."""
    
    def __init__(self, learning_rate=0.001, discount_factor=0.9, exploration_rate=0.0,
                batch_size=10, input_size=4, output_size=9, n_iterations=100, 
                num_samples=5, is_train=True):
        super().__init__()
        self.grid_size = (128, 128)
        self.num_samples = num_samples
        self.goal = np.array([self.grid_size[0] // 2, self.grid_size[1] - 1])
        self.np_random = np.random.default_rng()
        
        # Learning parameters
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.n_actions = output_size
        self.state_size = input_size
        self.model = NN(n_iterations=n_iterations,
            input_size=input_size,
            hidden_size=32,
            output_size=output_size,
            alpha=self.learning_rate,
            batch_size=batch_size,
            seed=0)

        # State discretization parameters
        self.position_bins = 16     # Discretize the grid into 64x64
        self.velocity_bins = 4     # Discretize velocity into 4 bins
        self.wind_bins = 8         # Discretize wind directions into 8 bins
        # if not is_train:
        self.load("/home/onyxia/work/stable_v2_RL_sailing_challenge/src/model_checkpoints.pt")
        self.old_model = deepcopy(self.model)
    
    def update_model(self,):
        self.old_model = deepcopy(self.model)
        self.old_model.model.eval()
        # print(f"#"*20 + " target model updated "+"#"*20)

    def act(self, observation):
        """Choose an action using epsilon-greedy policy."""
        if np.random.rand() < self.exploration_rate:
            a = np.random.randint(self.n_actions)
        else:
            a = self.pi(self.preprocess_state(observation))
        return a

    def learn(self, data):
        Xb = data[:, :self.state_size+1]

        next_states = data[:, self.state_size + 3:]  # s'
        rewards = data[:, self.state_size + 1]       # r
        terminals = data[:, self.state_size + 2]     # term

        Qmax = np.max(self.old_model.predict(next_states), axis=1)
        Yb = rewards + self.discount_factor * (1 - terminals) * Qmax
        self.model.fit(Xb, Yb)

    def pi(self, s):
        q = self.old_model.predict(s.reshape(1,-1))
        return int(np.argmax(q, axis=1)[0])

    def reset(self):
        """Reset the agent for a new episode."""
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


    def preprocess_state(self, observation):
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
        # v_magnitude = np.sqrt(vx**2 + vy**2)
        # if v_magnitude < 0.1:  # If velocity is very small, consider it as a separate bin
        #     v_bin = 0
        # else:
        #     v_bin = int(((v_direction + np.pi) / (2 * np.pi) * (self.velocity_bins-1)) + 1) % self.velocity_bins
        v_direction = np.arctan2(vy, vx)  # Range: [-pi, pi]
        
        # Discretize wind direction
        wind_direction = np.arctan2(wy, wx)  # Range: [-pi, pi]
        # wind_bin = int(((wind_direction + np.pi) / (2 * np.pi) * self.wind_bins)) % self.wind_bins
        
        # Return discrete state tuple
        return np.array([x_bin, y_bin, v_direction, wind_direction], dtype=np.float32)

def compute_input_size(num_samples):
    return 2 + 2 + 2 + num_samples**2*2 + num_samples**2 + num_samples*2 + num_samples

if __name__ == "__main__":
    import IPython
    import time
    import pandas as pd
    from tqdm import tqdm
    from copy import deepcopy
    from src.utils.network import NN
    from src.env_sailing import SailingEnv
    from src.wind_scenarios import get_wind_scenario

    capacity = 10_000
    batch_size = 128
    eps = 0.8
    C = 200
    gamma = 0.995
    max_steps = 500
    num_episodes = 5000
    seed = 42
    num_samples = 4
    input_size = 4

    env = SailingEnv(**get_wind_scenario('training_1'))
    n_actions = env.action_space.n

    obs0, _ = env.reset(seed=seed)
    deepql_agent = DeepQLearningAgent(learning_rate=0.001,batch_size=batch_size, n_iterations=4, 
                                    discount_factor=0.95, exploration_rate=eps,input_size=input_size, 
                                    output_size=n_actions, num_samples=num_samples)
                                        
    s0 = deepql_agent.preprocess_state(obs0)
    assert len(s0) == input_size, f"Expected {input_size}, got {len(s0)}"

    buffer = np.zeros((capacity, len(s0) * 2 + 3))
    step_counter = 0

    scenarios = ['training_1', 'training_2', 'training_3']
    rewards_history = []
    steps_history = []
    success_history = []

    start_time = time.time()
    print(f"Starting full training with {num_episodes} episodes across {len(scenarios)} scenarios...")

    for episode in tqdm(range(num_episodes)):
        scenario = scenarios[episode % 3]
        env = SailingEnv(**get_wind_scenario(scenario))
        goal = env.goal_position.copy()

        observation, info = env.reset(episode)
        s = deepql_agent.preprocess_state(observation)
        prev_dist = np.linalg.norm(info['position'] - goal)
        total_reward = 0.0
        
        for t in range(max_steps):
            step_counter+=1
            a = deepql_agent.act(observation)
            observation, r, term, trunc, info = env.step(a)
            s2 = deepql_agent.preprocess_state(observation)
            curr_dist = np.linalg.norm(info['position'] - goal)
            shaped_reward = r + (prev_dist - curr_dist) * 0.1
            # print(f"shaped reward: {shaped_reward}")
            if info.get('is_stuck', False):
                shaped_reward = -10.0
            # print(f"distances:  {prev_dist - curr_dist}")
            buffer[step_counter % capacity, :] = np.array(s.copy().tolist() + [a, shaped_reward, term] + s2.copy().tolist())
            total_reward+= r
            if r != 0:
                print(f"Non-zero reward: r={r}, term={term}, trunc={trunc}, info={info}")
            
            I = np.random.randint(min(step_counter, capacity), size=batch_size)
    
            data = buffer[I]
            prev_dist = curr_dist
            if step_counter < batch_size:
                continue
            deepql_agent.learn(data)
            
            s = s2.copy()

            if step_counter % C == 0:
                deepql_agent.update_model()

            if term or trunc:
                break
            
        rewards_history.append(total_reward)
        steps_history.append(step_counter + 1)
        success_history.append(term)
        deepql_agent.exploration_rate = max(0.05, deepql_agent.exploration_rate * 0.998)
    
        if (episode + 1) % 100 == 0:
            print(f"last total_reward: {total_reward}")
            recent = success_history[-50:]
            print(f"Episode {episode+1}/{num_episodes}: Success rate (last 100): {sum(recent)/len(recent)*100:.1f}%")


    deepql_agent.save("model_checkpoints.pt")

    training_df = pd.DataFrame({
        'episode': range(1, num_episodes + 1),
        'total_reward': rewards_history,
        'steps': steps_history, 'success': success_history, 
        'scenario': [scenarios[i % 3] for i in range(num_episodes)],
        'exploration_rate': [max(0.05, eps * 0.998**i) for i in range(num_episodes)]})

    training_df.to_csv('training_history.csv', index=False)
    print(f"Training data saved to training_history.csv")