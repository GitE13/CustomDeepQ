import gymnasium
import numpy
import random
import matplotlib.pyplot as pyplot
from fontTools.misc.bezierTools import epsilon

env = gymnasium.make("FrozenLake-v1", is_slippery=False)

def choose_action(state,epsilon):
    if random.random() < epsilon:
        return env.action_space.sample()
    else:
        return numpy.argmax(q_table[state])

num_states = env.observation_space.n
num_actions = env.action_space.n

print("States: ", num_states)
print("Actions: ", num_actions)

q_table = numpy.zeros((num_states,num_actions))

print(q_table)
print(q_table.shape)

LEARNING_RATE = 0.1
GAMMA = 0.95

EPSILON = 1.0
EPSILON_DECAY = 0.999
MIN_EPSILON = 0.01

EPISODES = 10000

def update_q_table(state, action, reward, next_state, terminated):
    current_q = q_table[state,action]
    if terminated:
        future_q = 0
    else:
        future_q = numpy.max(q_table[next_state])
    target = reward + GAMMA * future_q
    error = target - current_q
    new_q = current_q + LEARNING_RATE * error
    q_table[state,action] = new_q

episode_rewards = []

for episode in range(EPISODES):
    state,info = env.reset()
    done = False
    total_reward = 0
    while not done:
        action = choose_action(state,EPSILON)
        next_state, reward, terminated, truncated, info = env.step(action)
        update_q_table(state,action,reward,next_state,terminated)
        state = next_state
        total_reward += reward
        done = terminated or truncated
    episode_rewards.append(total_reward)
    EPSILON = max(MIN_EPSILON, EPSILON * EPSILON_DECAY)
    if (episode + 1) % 1000 == 0:
        print("Episode:",episode+1)
        print("Epsilon:",round(epsilon,3))
        print(total_reward)
