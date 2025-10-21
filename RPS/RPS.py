from kaggle_environments import make

env = make("rps", debug=True)

agent_0 = "copy_opponent.py"
agent_1 = "eps_greedy.py"
env.reset()
env.run([agent_0, agent_1])
sim = env.render(mode="html", width=800, height=700)
print("Simulation completed")
f = open("sim.html", 'w')
print("{} : {} -- {} : {}".format(agent_0, env.state[0]['reward'], env.state[1]['reward'], agent_1))
f.write(sim)
f.close()