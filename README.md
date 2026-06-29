# <img width="100" height="100" alt="image" src="https://github.com/user-attachments/assets/7c1e8395-3070-44ae-9136-097d6b35dcbd" />  **The Treasure Hunt Game** <img width="100" height="100" alt="image" src="https://github.com/user-attachments/assets/7c1e8395-3070-44ae-9136-097d6b35dcbd" /> 

---
### The work that was done on this project: 

---

*I was given the majority of the supporting functions including*<br>
The Maze array<br>
The functions that were given: 
- show()
- play_game()
- completion_check()
- build_model()
- train_step()
<br>
<br>
Portions of qtrain() were created by e in this project. Specifically portions in the epoch / training loop: <br>

``` 
    for epoch in range(n_epoch):  
        # restting the maze at random legal spaces
        qmaze.reset(random.choice(qmaze.free_cells))

        # get the current state of the maze
        envstate = qmaze.observe()

        #resetting the game variables
        loss = 0.00
        n_episodes = 0
        game_status = 'not_over'

        # keep playing until the game is over
        while game_status == 'not_over':

            # recording the previous state
            previous_envstate = envstate

            # either choosing to explore with a random valid action or get the best exploitation action
            if np.random.rand() <= epsilon:
                action = random.choice(qmaze.valid_actions())
            else:
                q_values = model.predict(envstate, verbose=0)
                action = np.argmax(q_values[0])

            # taking the action
            envstate, reward, game_status = qmaze.act(action)

            # Storing each episode in memory
            experience.remember([previous_envstate, action, reward, envstate, game_status])

             # training on each step
            inputs, targets = experience.get_data(batch_size=data_size)
            batch_loss = train_step(inputs, targets).numpy()

            # record the loss
            loss += batch_loss
  ``` 

<br>

---

### Connect your learning from throughout this course to the larger field of computer science:

---

*What do computer scientists do and why does it matter?*<br>
> Computer scientists identify real-world probems and create viable solutions. Not only by building software, but by building a secure <br>
infrastructure that can be used to build on. Sinse technology is everywhere, this type of focus and solutions could be integrated into <br>
almost all aspects of our lives.<br>

*How do I approach a problem as a computer scientist?*<br>
> Approaching a problem as a computer scientist would be to find the most simple solution for a problem <br>
that is sustainable and easy to maintain for future generations. <br>
Thinking as what a user would encounter is one of the approaches that I use <br>
today as an application developer. We get requests for upgrades for our software <br>
and I get into the mindset of how the user would want the software to act like. <br>

*What are my ethical responsibilities to the end user and the organization?*
> You are responsible for how data is being used. Not only that but being <br>
Transparent on how and what type of user data is used. What your intentions are <br>
with user data if any is collected. <br><br>
I took a lot away from the OpenAI Model Policy : https://openai.com/careers/model-policy-san-francisco/ <br>
A significant amount of work went into making users aware of how models are trained and why  they see results they get.<br>
The Model Policy also allows users (and non-users) of chatGPT to contribute or offer suggestions. It turns <br>
into a more community driven document rather than proprietary 


