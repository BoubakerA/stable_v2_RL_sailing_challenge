import torch
import numpy as np
from copy import deepcopy
from src.agents.base_agent import BaseAgent
from src.utils.network import NN


class DeepQLearningAgent(BaseAgent):

    def __init__(self, learning_rate=0.0001, discount_factor=0.95, exploration_rate=0.0,
                batch_size=10, input_size=13, output_size=9, n_iterations=100,
                num_samples=5, hidden_size=128, is_train=False):
        super().__init__()
        self.grid_size = (128, 128)
        self.num_samples = num_samples
        self.goal = np.array([self.grid_size[0] // 2, self.grid_size[1] - 1])
        self.np_random = np.random.default_rng()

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

    def update_model(self, tau=0.005):
        target_net_state_dict = self.old_model.model.state_dict()
        policy_net_state_dict = self.model.model.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = (policy_net_state_dict[key] * tau
                                         + target_net_state_dict[key] * (1 - tau))
        self.old_model.model.load_state_dict(target_net_state_dict)
        self.old_model.model.eval()

    def hard_update_model(self):
        self.old_model = deepcopy(self.model)
        self.old_model.model.eval()

    def act(self, observation):
        if np.random.rand() < self.exploration_rate:
            return np.random.randint(self.n_actions)
        return self.pi(self.preprocess_state(observation))

    def learn(self, data):
        Xb = data[:, :self.state_size + 1]
        next_states = data[:, self.state_size + 3:]
        rewards = data[:, self.state_size + 1]
        terminals = data[:, self.state_size + 2]

        # Double DQN
        next_q_online = self.model.predict(next_states)
        best_actions = np.argmax(next_q_online, axis=1)
        next_q_target = self.old_model.predict(next_states)
        Qmax = next_q_target[np.arange(len(best_actions)), best_actions]

        Yb = rewards + self.discount_factor * (1 - terminals) * Qmax
        self.model.fit(Xb, Yb)

    def pi(self, s):
        q = self.model.predict(s.reshape(1, -1))
        return int(np.argmax(q, axis=1)[0])

    def reset(self):
        pass

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def save(self, path):
        torch.save(self.model.model.state_dict(), path)

    def load(self, path):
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
            speed / (speed + 1),
            wind_speed / (wind_speed + 1),
            np.cos(goal_angle), np.sin(goal_angle),
            dist_goal / 181.0,
            np.cos(wind_angle - goal_angle),  # wind-goal alignment
            np.cos(v_angle - goal_angle),     # velocity-goal alignment
        ], dtype=np.float32)


if __name__ == "__main__":
    import math
    import time
    import pandas as pd
    from tqdm import tqdm
    from src.utils.network import NN
    from src.env_sailing import SailingEnv
    from src.wind_scenarios import get_wind_scenario

    is_train = True

    EPS_START = 0.9
    EPS_END = 0.05
    EPS_DECAY = 3000

    capacity = 100_000
    batch_size = 128
    eps = EPS_START if is_train else 0.0
    C = 200           # soft update every step
    max_steps = 500
    num_episodes = 10000
    seed = 42
    learning_starts = 5000
    input_size = 13
    learning_rate = 3e-4
    discount_factor = 0.95
    patience = 800
    episodes_without_improvement = 0
    MIN_RELIABLE_BEST = 0.5

    # Success replay buffer
    success_capacity = 5000
    success_buffer = None
    success_counter = 0

    env = SailingEnv(**get_wind_scenario('training_1'))
    n_actions = env.action_space.n
    obs0, _ = env.reset(seed=seed)

    deepql_agent = DeepQLearningAgent(
        learning_rate=learning_rate,
        batch_size=batch_size,
        n_iterations=4,
        discount_factor=discount_factor,
        exploration_rate=eps,
        input_size=input_size,
        output_size=n_actions,
        hidden_size=128,
        is_train=is_train
    )

    if not is_train:
        from src.utils.save_dql_agent import save_dqn_agent
        save_dqn_agent(deepql_agent, [64, 127], "my_saved_agent.py")
        exit(0)

    s0 = deepql_agent.preprocess_state(obs0)
    assert len(s0) == input_size, f"Expected {input_size}, got {len(s0)}"

    buffer = np.zeros((capacity, len(s0) * 2 + 3))
    success_buffer = np.zeros((success_capacity, len(s0) * 2 + 3))

    step_counter = 0
    scenarios = ['training_1', 'training_2', 'training_3']
    rewards_history = []
    steps_history = []
    success_history = []
    best_success_rate = 0.0
    best_buffer = None
    best_step_counter = 0

    print(f"Starting training with {num_episodes} episodes across {len(scenarios)} scenarios...")

    for episode in tqdm(range(num_episodes)):
        scenario = np.random.choice(scenarios)
        env = SailingEnv(**get_wind_scenario(scenario))
        goal = env.goal_position.copy()

        observation, info = env.reset(episode)
        s = deepql_agent.preprocess_state(observation)
        prev_dist = np.linalg.norm(info['position'] - goal)
        total_reward = 0.0
        episode_transitions = []

        for t in range(max_steps):
            step_counter += 1
            a = deepql_agent.act(observation)
            observation, r, term, trunc, info = env.step(a)
            s2 = deepql_agent.preprocess_state(observation)
            curr_dist = np.linalg.norm(info['position'] - goal)

            shaped_reward = r + (prev_dist - curr_dist) * 0.1
            if info.get('is_stuck', False):
                shaped_reward = -10.0

            transition = np.array(s.tolist() + [a, shaped_reward, term] + s2.tolist())
            buffer[step_counter % capacity] = transition
            episode_transitions.append(transition)
            total_reward += r

            max_index = min(step_counter, capacity)
            prev_dist = curr_dist
            s = s2.copy()

            if step_counter < learning_starts:
                if term or trunc:
                    break
                continue

            # Mix regular + success buffer samples
            if success_counter > batch_size // 4:
                n_success = batch_size // 4
                n_regular = batch_size - n_success
                I_reg = np.random.choice(max_index, n_regular, replace=False)
                I_suc = np.random.choice(min(success_counter, success_capacity), n_success, replace=False)
                data = np.vstack([buffer[I_reg], success_buffer[I_suc]])
            else:
                I = np.random.choice(max_index, batch_size, replace=False)
                data = buffer[I]

            deepql_agent.learn(data)
            deepql_agent.update_model()  # soft update every step

            if term or trunc:
                break

        # Store successful episode in success buffer
        if r > 0 and len(episode_transitions) > 0:
            for trans in episode_transitions:
                success_buffer[success_counter % success_capacity] = trans
                success_counter += 1

        rewards_history.append(total_reward)
        steps_history.append(t + 1)
        success_history.append(r > 0)

        deepql_agent.exploration_rate = EPS_END + (EPS_START - EPS_END) * \
            math.exp(-1. * step_counter / EPS_DECAY)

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

            success_rate = np.mean(eval_successes)
            mean_reward = np.mean(eval_rewards)
            print(f"Eval success rate: {success_rate:.2f}, mean reward: {mean_reward:.2f}")

            if success_rate > best_success_rate:
                best_success_rate = success_rate
                episodes_without_improvement = 0
                deepql_agent.save("model_checkpoints.pt")
                best_buffer = buffer.copy()
                best_step_counter = step_counter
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
                deepql_agent.hard_update_model()
                buffer = best_buffer.copy()
                step_counter = best_step_counter
                deepql_agent.exploration_rate = max(0.2, deepql_agent.exploration_rate)

    num_performed_episodes = len(rewards_history)
    training_df = pd.DataFrame({
        'episode': range(1, num_performed_episodes + 1),
        'total_reward': rewards_history,
        'steps': steps_history,
        'success': success_history,
        'scenario': [scenarios[i % 3] for i in range(num_performed_episodes)],
    })
    training_df.to_csv('training_history.csv', index=False)
    print(f"Training complete. Best success rate: {best_success_rate:.2f}")