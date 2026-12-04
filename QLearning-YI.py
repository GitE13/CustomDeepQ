import gymnasium
import numpy
import random
import matplotlib.pyplot as pyplot
from fontTools.misc.bezierTools import epsilon
MAP_NAME = "8x8"
env = gymnasium.make("FrozenLake-v1", is_slippery=True
                     ,map_name=MAP_NAME)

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

LEARNING_RATE = 0.05
GAMMA = 0.9995

EPSILON = 1.0
EPSILON_DECAY = 0.9999
MIN_EPSILON = 0.01

EPISODES = 100000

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
def evaluate():
    state, info = env.reset()
    wins = 0
    games = 0
    for episode in range(1000):
        state,info = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = choose_action(state,0)
            next_state, reward, terminated, truncated, info = env.step(action)
            update_q_table(state,action,reward,next_state,terminated)
            state = next_state
            total_reward += reward
            done = terminated or truncated
        games += 1
        if total_reward == 1:
            wins += 1
    print("Winrate:", wins/games)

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
        print("Epsilon:",EPSILON)
        if (episode + 1) % 10000 == 0:
            evaluate()
        print()
window = 1000
average_rewards = numpy.convolve(episode_rewards, numpy.ones(window)/window, mode="valid")
pyplot.plot(range(window,EPISODES+1),average_rewards)
pyplot.title("Q-Learning Training Performance")
pyplot.xlabel("Episode")
pyplot.ylabel("Average Reward")
pyplot.show()


env.close()
test_env = gymnasium.make("FrozenLake-v1", is_slippery=True,
                          render_mode="human",
                          map_name=MAP_NAME)
state,info = test_env.reset()
done = False
total_reward = 0
while not done:
    action = numpy.argmax(q_table[state])
    state, reward, terminated, truncated, info = test_env.step(action)
    total_reward += reward
    done = terminated or truncated
print("Final reward:", total_reward)
test_env.close()