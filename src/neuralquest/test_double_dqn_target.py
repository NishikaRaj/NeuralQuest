
import torch

# Simulated Q-values
policy_q_values = torch.tensor(
    [[5.0, 12.0, 8.0, 3.0]]
)

target_q_values = torch.tensor(
    [[20.0, 7.0, 15.0, 4.0]]
)

reward = 10.0
gamma = 0.95

# Standard DQN
standard_target = (
    reward + gamma * target_q_values.max(dim=1).values
)

# Double DQN

# Step 1: Policy network selects the best action
selected_action = policy_q_values.argmax(
    dim=1,
    keepdim=True
)

# Step 2: Target network evaluates that action
evaluated_value = target_q_values.gather(
    1,
    selected_action
).squeeze(1)

double_dqn_target = (
    reward + gamma * evaluated_value
)

print("DOUBLE DQN TARGET VERIFICATION")
print("--------------------------------")

print("Policy Q-values:", policy_q_values)
print("Target Q-values:", target_q_values)

print("Selected action:", selected_action.item())
print("Evaluated target Q-value:", evaluated_value.item())

print("Standard DQN target:", standard_target.item())
print("Double DQN target:", double_dqn_target.item())

assert selected_action.item() == 1
assert standard_target.item() == 29.0
assert abs(double_dqn_target.item() - 16.65) < 1e-5

print("\nAll Double DQN verification tests passed!")
