def save_dqn_agent(agent, goal, output_path):
    """
    Exports the trained DQN agent as a self-contained Python file
    with weights/biases hardcoded as numpy lists.
    
    Args:
        agent: trained DeepQLearningAgent
        goal: list [x, y] e.g. [64, 127]
        output_path: where to write the .py file
    """
    # Extract weights and biases layer by layer
    weights = []
    biases = []
    for name, param in agent.model.model.named_parameters():
        if 'weight' in name:
            weights.append(param.detach().cpu().numpy().tolist())
        elif 'bias' in name:
            biases.append(param.detach().cpu().numpy().tolist())

    code = f'''import numpy as np
from evaluator.base_agent import BaseAgent

class MyAgent(BaseAgent):
    def __init__(self):
        super().__init__()

        self.weights = {weights}
        self.biases = {biases}
        self.goal = {goal}

    def _forward(self, x):
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            W = np.array(W)
            b = np.array(b)
            x = x @ W.T + b
            if i < len(self.weights) - 1:  # ReLU on all but last layer
                x = np.maximum(0, x)
        return x

    def act(self, observation):
        s = self.preprocess_state(observation)
        q = self._forward(s.reshape(1, -1))
        return int(np.argmax(q, axis=1)[0])
    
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

    def reset(self):
        pass

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)
'''

    with open(output_path, 'w') as f:
        f.write(code)
    print(f"Agent saved to {output_path}")