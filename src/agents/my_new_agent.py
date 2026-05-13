import torch
import numpy as np
from copy import deepcopy
# from src.agents.base_agent import BaseAgent
# from src.utils.network import NN
from agents.base_agent import BaseAgent
from utils.network import NN

class DeepQLearningAgent(BaseAgent):
    """A simple Deep Q-learning agent for the sailing environment using only local information."""
    
    def __init__(self, learning_rate=0.0001, discount_factor=0.9, exploration_rate=0.0,
                batch_size=10, input_size=11, output_size=9, n_iterations=100, 
                num_samples=5, hidden_size=32, is_train=False):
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
            hidden_size=hidden_size,
            output_size=output_size,
            alpha=self.learning_rate,
            batch_size=batch_size,
            seed=0)

        if not is_train:
            self.load("/home/onyxia/work/stable_v2_RL_sailing_challenge/src/model_checkpoints.pt")

        self.old_model = deepcopy(self.model)
    
    def update_model(self,):
        TAU = 0.005
        # Soft update of the target network's weights
        # θ′ ← τ θ + (1 −τ )θ′
        target_net_state_dict = self.old_model.model.state_dict()
        policy_net_state_dict = self.model.model.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
        self.old_model.model.load_state_dict(target_net_state_dict)
        self.old_model.model.eval()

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
        
        next_q_online = self.model.predict(next_states)
        best_actions = np.argmax(next_q_online, axis=1)

        next_q_target = self.old_model.predict(next_states)
        Qmax = next_q_target[
                np.arange(len(best_actions)), best_actions]
        Yb = rewards + self.discount_factor * (1 - terminals) * Qmax
        self.model.fit(Xb, Yb)

    def pi(self, s):
        q = self.model.predict(s.reshape(1,-1))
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
        x, y = observation[0], observation[1]
        vx, vy = observation[2], observation[3]
        wx, wy = observation[4], observation[5]

        goal_dx = self.goal[0] - x
        goal_dy = self.goal[1] - y

        dist_goal = np.sqrt(goal_dx**2 + goal_dy**2)

        speed = np.sqrt(vx**2 + vy**2)
        wind_speed = np.sqrt(wx**2 + wy**2)

        v_angle = np.arctan2(vy, vx)
        wind_angle = np.arctan2(wy, wx)
        goal_angle = np.arctan2(goal_dy, goal_dx)

        return np.array([
            x / 128, y / 128,
            np.cos(v_angle), np.sin(v_angle),
            np.cos(wind_angle), np.sin(wind_angle),
            np.tanh(speed),       
            np.tanh(wind_speed),
            np.cos(goal_angle), np.sin(goal_angle),
            dist_goal / 181.0
            ], dtype=np.float32)



if __name__ == "__main__":
    import IPython
    import time
    import pandas as pd
    from tqdm import tqdm
    from copy import deepcopy
    from src.utils.network import NN
    from src.env_sailing import SailingEnv
    from src.wind_scenarios import get_wind_scenario

    is_train = False
    capacity = 100_000
    batch_size = 128
    eps = 0.8 if is_train else 0.0
    C = 2000
    gamma = 0.995
    max_steps = 500
    num_episodes = 8000
    seed = 42
    num_samples = 4
    learning_starts = 5000
    input_size = 11
    learning_rate = 3e-4
    patience = 500
    episodes_without_improvement = 0
    MIN_RELIABLE_BEST = 0.5

    env = SailingEnv(**get_wind_scenario('training_1'))
    n_actions = env.action_space.n

    obs0, _ = env.reset(seed=seed)
    deepql_agent = DeepQLearningAgent(learning_rate=learning_rate,batch_size=batch_size, n_iterations=4, 
                                    discount_factor=0.95, exploration_rate=eps,input_size=input_size, 
                                    output_size=n_actions, num_samples=num_samples,hidden_size=32,
                                    is_train=is_train)
    if not is_train:
        from src.utils.save_dql_agent import save_dqn_agent
        save_dqn_agent(deepql_agent, [64, 127], "my_saved_agent.py")
        exit(0)

                                        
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
    
    best_success_rate = 0.0

    for episode in tqdm(range(num_episodes)):
        scenario = np.random.choice(scenarios)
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

            max_index = min(step_counter, capacity)
            prev_dist = curr_dist
            s = s2.copy()
            
            if step_counter < batch_size or step_counter < learning_starts:
                if term or trunc:
                    break
                else:
                    continue

            I = np.random.choice(
                max_index,
                batch_size,
                replace=False
            )
    
            data = buffer[I]
            

            deepql_agent.learn(data)
            

            # if step_counter % C == 0:
            deepql_agent.update_model()
            if term or trunc:
                break


        rewards_history.append(total_reward)
        steps_history.append(step_counter + 1)
        success = (r>0)
        success_history.append(success)
        deepql_agent.exploration_rate = max(0.05, deepql_agent.exploration_rate * 0.998)
    
        if (episode + 1) % 100 == 0:
            eval_rewards = []
            eval_successes = []

            old_eps = deepql_agent.exploration_rate
            deepql_agent.exploration_rate = 0.0

            deepql_agent.model.model.eval()
            for i in range(60):
                eval_env = SailingEnv(**get_wind_scenario(scenarios[i % 3]))
                obs, info = eval_env.reset(seed=seed + i)

                total_eval_reward = 0
                success = False

                for t in range(max_steps):

                    action = deepql_agent.act(obs)

                    obs, reward, term, trunc, info = eval_env.step(action)

                    total_eval_reward += reward

                    if reward > 0:
                        success = True

                    if term or trunc:
                        break

                eval_rewards.append(total_eval_reward)
                eval_successes.append(success)

            deepql_agent.model.model.train()
            deepql_agent.exploration_rate = old_eps
            

            mean_reward = np.mean(eval_rewards)
            success_rate = np.mean(eval_successes)

            if success_rate > 0.7:
                deepql_agent.exploration_rate *= 0.95
            elif success_rate < 0.3:
                deepql_agent.exploration_rate = min(0.8, deepql_agent.exploration_rate * 1.1) 

            print(
                f"Eval success rate: {success_rate:.2f}, "
                f"mean reward: {mean_reward:.2f}")

            if success_rate > best_success_rate:
                best_success_rate = success_rate
                deepql_agent.save("model_checkpoints.pt")
                episodes_without_improvement = 0
                print(f"New best model saved: {success_rate:.2f}")
            else:
                if step_counter > learning_starts:
                    episodes_without_improvement += 100

            if episodes_without_improvement >= patience and best_success_rate >= MIN_RELIABLE_BEST:
                print(f"Early stopping at episode {episode+1}, best: {best_success_rate:.2f}")
                break

            if success_rate < best_success_rate - 0.3 and best_success_rate >= MIN_RELIABLE_BEST:
                print("Performance collapsed, reloading best model...")
                deepql_agent.load("model_checkpoints.pt")
                deepql_agent.update_model()
                deepql_agent.exploration_rate = min(0.3, deepql_agent.exploration_rate * 1.5)



    num_performed_episodes = len(rewards_history)
    training_df = pd.DataFrame({
        'episode': range(1, num_performed_episodes + 1),
        'total_reward': rewards_history,
        'steps': steps_history, 'success': success_history, 
        'scenario': [scenarios[i % 3] for i in range(num_performed_episodes)],
        'exploration_rate': [max(0.05, eps * 0.998**i) for i in range(num_performed_episodes)]})

    training_df.to_csv('training_history.csv', index=False)
    print(f"Training data saved to training_history.csv")