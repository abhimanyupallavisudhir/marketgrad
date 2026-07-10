## Intro

Intuitively speaking, it is reasonable to imagine that utility functions and identities are equivalent in a deep sense:

1. Both are "arbitrary": the choice of utility function, nor the co-ordinated  choice of equilibrium (or whatever) are determined by existing rules of rationality.
2. Purely predictive agents (i.e. **non-embedded** agents, _not_ Predict-o-matic) do not have identities; their beliefs are completely specified by Bayes (in the limit of all information being supplied). [I mean sure you could say that some priors may not allow convergence to the same thing, or debate what it means to take the limit of "all information being supplied", or talk about boundedly rational agents having "globally inconsistent" beliefs, but this seems like a qualitatively different thing.]

So ideally, we would like to have a theory where internal sub-agent co-ordination is equivalent to a choice of utility function. More precisely: the theory should connect this to _reward_ (which ultimately "selects" or trains the identity), and build a satsifying picture that explains how that exogenous reward itself fits into a broader predictive-processing-only picture.

The picture I expect right now is vaguely something like:
- "the universe as a whole" (or closed systems more generally) do not have identities/utility functions, but individual sub-agents do
- Identities are the result of the universe hierarchically enforcing its will on its sub-agents via reward/selection. [But the question of exactly how actions i.e. things causally determined by agent beliefs, emerge, should be clarified].
- Reward has to do with constraints in statistical mechanics

This intuition is largely based on Point 2, and also the suggestive connection between evolutionary fitness functions and Bayesian evidence ([Harper 2009, The Replicator Equation as an Inference Dynamic](https://arxiv.org/abs/0911.1763)), which supports the idea that evolutionary selection is somehow the universe "inserting its information" into an agent.

I intend to split my research into two broad directions which we may term the "thermodynamic" section and the "economic" section. For the former, I need to understand statistical mechanics (as well as stuff like Bayesian mechanics, thermodynamic bounded rationality and active inference) first.

Re: the latter, markets provide a natural and reasonably general model of "agents comprised of sub-agents" that it becomes quite reasonable to study the sub-agents' co-ordination:

- By the first fundamental theorem of welfare economics, markets are super-agents, i.e. have a global utility function. The extent to which they deviate from being agents is determined by their internal frictions (transaction costs, information asymmetry). 
- Co-ordination shows up all the time in markets: in the form of network effects, industrial clustering etc. A minimal example (basically the economic version of stag hunt) is shown below.
- A graph model, where exogenous consumer rewards are propagated through the market, feels like a natural model for this "hierarchical selection" intuition (though not the only one; e.g. evolutionary selection is different).
- Prediction markets may be a good setting to think about whether/how embedding a predictive agent in the world automatically turns it agentic a la Predict-o-matic. Granted, prediction markets are different from the market model I am currently studying, but maybe some connection can eventually be made, think of contingent assets as goods and thinking about what a "production economy" of such goods looks like. **To-do.**
- [vague/weird intuition] Markets of course consist of agents who themselves are modeled as having utility functions. Still, if we study the mechanism by which different global utility functions may emerge, we could think of modeling those agents themselves as being markets, ad infinitum without any utility functions. Or something like that.
- Prices are beliefs/information. If my intuition about a markets-beliefprop analogy is correct, this would bring us closer to "purely predictive agents" from which utility functions arise.
- [vague/weird intuition] The markets-backprop equivalence suggests there may be something special/fundamnetal about markets for understanding intelligence quite broadly.


## Market model

Here is how we will define a "market".

There is a vector space $\mathbb{Q}$ in which quantity vectors live (so its dimensionalty is the number of unique goods). There is a directed graph, where every node $i$ is a "factory" labelled with production function $f_i:\mathbb{Q}\to\mathbb{Q}$ and every edge $ij$ is labelled by a quantity vector $q_{ij}\in\mathbb{Q}$. The graph is subject to physical constraints:

$$f_i(x_i)=y_i$$

Where $x_i=\sum_k q_{ki}$ and $y_i=\sum_j q_{ij}$. Furthermore some nodes, called "consumers" have a utility function $U_i(x_i,y_i)$.

Given this, there are many optimization algorithms we can run on this graph, implemented in [this Python library](https://github.com/abhimanyupallavisudhir/marketgrad). The most straightforward one is: just optimize for total (weighted) utility by running backprop on the graph (though there are some adjustments we have to make, because this is a constrained optimization rather than an unconstrained one: thus the gradients on quantities don't go to zero but rather reach an equilibrium of forces). **To-do:** A more realistic, decentralized algorithm that tracks cash payments and wealths/budgets, which will help us think of these utility functions as "rewards".

### Backprop


Introduce Lagrange multipliers $\lambda_i$ for the production constraints:

$$\mathcal L = \sum_i U_i(x_i,y_i) -\sum_i \lambda_i\cdot (y_i-f_i(x_i))$$

Now differentiate with respect to an edge flow $q_{i\to j}$. This edge appears as part of $i$'s output $y_i$, and as part of $j$'s input $x_j$. Therefore

$$0=\nabla_{y_i}U_i+ \nabla_{x_j}U_j-\lambda_i+J_{f_j}(x_j)^\top\lambda_j$$


So, for an active edge $i\to j$,


$$\lambda_i=\nabla_{y_i}U_i+\nabla_{x_j}U_j+J_{f_j}(x_j)^\top\lambda_j$$

i.e. the price of output from $i$ equals the direct marginal utility/cost at $i$, plus the direct marginal utility at $j$, plus the downstream production value obtained by sending the good through $j$. The term $J_{f_j}(x_j)^\top\lambda_j$ is a vector-Jacobian product; this is the backpropagation operation.

However, raw edge quantities $q_{i\to j}$ are not free variables, because they must satisfy the constraint $\sum_j q_{i\to j}=y_i$. So instead parameterize quantity flows using routing shares:

$$q_{i\to j}=s_{ij}\odot y_i$$

with

$$s_{ij,g}\geq 0,\qquad \sum_j s_{ij,g}=1$$

For the shares parameterization, the forward computation is (where $\odot$ indicates the elementwise product, and $r_i$ is an exogenous resource endowment if any):

$$x_i = r_i+\sum_h s_{hi}\odot y_h$$

$$y_i=f_i(x_i)$$

Define adjoints:

$$a_i=\frac{\partial W}{\partial x_i},\qquad b_i=\frac{\partial W}{\partial y_i}$$

Differentiation gives:

$$b_i=\nabla_{y_i}U_i+\sum_j s_{ij}\odot a_j$$

and

$$
a_i=\nabla_{x_i}U_i+J_{f_i}(x_i)^\top b_i$$

These are exactly the same equations as price propagation. The adjoint $a_i$ is the marginal value of delivering one more input bundle to node $i$, and $b_i$ is the marginal value of one more output bundle from node $i$. Thus:

$$\text{backpropagated gradient}=\text{shadow price}$$

The gradient with respect to a routing share is

$$\frac{\partial W}{\partial s_{ij}} = y_i\odot a_j$$

So the optimization rule is: send more of node $i$'s output to destinations $j$ with higher marginal input value $a_j$. For example, entropic mirror ascent gives

$$s_{ij,g}^{new} = \frac{s_{ij,g}\exp(\eta a_{j,g})}{\sum_k s_{ik,g}\exp(\eta a_{k,g})}$$

At equilibrium, all active destinations of the same good from the same source have equal marginal value:

$$a_{j,g}=a_{k,g}$$

whenever

$$q_{i\to j,g}>0,\qquad q_{i\to k,g}>0$$

It is interesting to think about exactly what kind of neural network markets correspond to. As stated it is not exactly a usual MLP (though maybe I can make a linear market analogous to a usual MLP, slightly differently from what we have done here); it is a neural network with some kind of routing gates. ChatGPT tells me that it reminds it of attention. **To-do.**

### Beliefprop analogy

There also appears to be a superficial analogy between markets and belief propagation. We shall try to make it precise.

In belief propagation, the message from node $j$ to node $i$ (which summarizes the information $j$ has about $i$, both from its own info and from that conveyed to it recursively) is:

$$m_{j\to i}(x_i) = \sum_{x_j}P(x_j,x_i)\prod_k m_{k\to j}(x_j)$$

And the final probability on $x_i$ is obtained by multiplying all such incoming messages.

While in markets we may have that the price vector from node $j$ to $i$ (i.e. the prices that $j$ "backpropagates" to its input node $i$) as:

$$p_{ji} = dU_j/dq_{ij} + \max_k [\nabla f_j(q_{ij}) \cdot p_{kj} ]$$

(Where $\nabla$ is the Jacobian. OK you can't take the max of a vector; this is a shorthand for taking the max at each co-ordinate/good.)

This is different from the algorithm we've been discussing, but it makes sense too. 

Immediately it seems the space of possibilities that $x_i$, $x_j$ etc. take, correspond to vector co-ordinates (i.e. functions get replaced by finite-dimensional vectors). So we can also think of the original beliefprop equation as a matrix product, where we think of $m_{k\to j}$ as a vector over the support of $x_j$:

$$m_{j\to i} = [P(x_j, x_i)] \prod_k m_{k\to j}$$

A key difference seems to be this "multiplicative" nature: where these "price vectors" get multiplied pointwise in belief propagation. The $dU_j/dq_{ij}$ may be a red herring; maybe the right way to do it is to include this consumption term among the competing uses in the $\max$. The $\max$ may actually be a red herring; many other similar algorithms may converge to the same equilibrium in markets.

Maybe the fundamental root of this difference has to do with the fact that in markets, prices for a good are supposed to ultimately capture all information about the "same" thing (i.e. $p_{ji}$ and $p_{ji'}$ should converge), while these messages are genuinely restricted to those edges alone. **To-do:** think.


### Co-ordination in markets

Here is the simplest example of a market that exhibits co-ordination problems, which is the markets equivalent of stag hunt. Real examples of network effects etc often include stuff like the consumers also being workers (in social networks) etc, but none of that is central; the core is just this.

There are four goods: A1, A2, B1, B2. There are four factories that produce each of these goods, and two resource nodes that produce the goods A and B. Goods A1 and A2 use a common resource A at cost 2; goods B1 and B2 produce the common resource B at cost 2. There is one consumer, who likes (A1 AND B1) with utility 10, (A2 AND B2) with utility 5, but nothing will make his utility exceed 10. I.e. A1 and B1 are complements, B1 and B2 are complements, and the two pairs are substitutes for each other.

Then both (A1, B1) and (A2, B2) are equilibria but only the former is Pareto-efficient/maximizes total utility.

Similar analogs can probably be constructed for other co-ordination problem games: Prisoner's dilemma etc. The advantage of using a market mechanism is it provides a natural framework to fit the game into a broader game with reward etc. that may let us think about the "hierarchical optimization" stuff in a natural way.

Also, interestingly: I asked AI and it told me this setting actually does not violate the axioms of the first funamental theorem of welfare economics. Instead, the issue is that (A2, B2) is a Nash equilibrium but not a Walrasian equilibrium. Might be relevant. **To-do:** figure this out.

### Model with unused capacity

When trying to figure out what a "natural" market algorithm on a market graph would look like (something that sees the agents as making their own decisions maximizing self-interest, and uses cash transfers and budgets/wealths), I realized that a lot of the standard optimization algorithms break physical constraints throughout the optimization until convergence is actually achieved. 

But maybe this is for a reason. **To-do:** think about this from the perspective of a factory. And think of a model where factorie have "unused capacities" or default nodes which provide zero utility where they put their goods to ensure constraints are met.

## Understanding Thermodynamics

I'm reading this: https://yuxi.ml/essays/statistical-mechanics

## To-dos

- Prediction markets may be a good setting to think about whether/how embedding a predictive agent in the world automatically turns it agentic a la Predict-o-matic. Granted, prediction markets are different from the market model I am currently studying, but maybe some connection can eventually be made, think of contingent assets as goods and thinking about what a "production economy" of such goods looks like. **To-do.**
**To-do:** A more realistic, decentralized algorithm that tracks cash payments and wealths/budgets, which will help us think of these utility functions as "rewards".
