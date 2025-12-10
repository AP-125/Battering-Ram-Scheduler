# Battering Ram Scheduler
We create a custom scheduler, "Battering Ram." This scheduler is essentially CosineAnnealingWarmRestarts, but with a stored "checkpoint" model version that gets continuously updated and reloaded each annealing period during training.

Specifically, one passes as a parameter a reward function, which takes in the nn.Module and outputs a numerical reward evaulating the model. At the end of each annealing period, the new reward is measured, and if it exceeds the previous best reward (or if it satisfies some other custom condition), the model weights stay updated and the stored checkpoint is also updated to reflect those weights as training continues. If it doesn't exceed the previous best reward, the model checkpoint is reloaded and training "starts fresh" from that point.

The intention behind this scheduler is that frequently the differentiable loss function that one needs to train with isn't actually the best way of evaluating how the model "really works." By continuously keeping track of the "true" non-differentiable evaluation metric and being sure that it's always improving, one can be sure that weight updates are always moving in the direction of improved performance, rather than having loss improvements diverge from "true evaluation" improvements.

## Example Usage
I uploaded in the test folder an example of training my Wordle player using this scheduler. The loss is a cross-entropy loss based on the logit associated with the correct guess, but the non-differentiable reward function is a combination of the success rate (i.e. how many words guessed in at most 6 tries) and average number of guesses until correct over 1000 random words.

`scheduler = BatteringRam(optimizer=opt, model=model, T=60_000, eta_min=5e-5, reward_func=reward_func, warmup_steps=warmup_steps)`

Unfortunately it's not quite a minimal example, but it is a "real-world" application.