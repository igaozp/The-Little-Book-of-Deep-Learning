# 3 训练 / 3 Training

<!-- ZH -->
第 3 章 训练 正如第 1.1 节中所介绍的，训练模型包括最小化损失函数 ℒ(w)，它反映了预测器 f(·;w) 在训练集 𝒟 上的性能。由于模型通常非常复杂，并且其性能与损失函数最小化程度直接相关，因此这种最小化是一个关键挑战，涉及计算和数学困难。

<!-- EN -->
Chapter 3 Training As introduced in § 1.1, training a model consists of minimizing a loss ℒ(w) which reflects the performance of the predictor f(·;w) on a training set 𝒟. Since models are usually extremely complex, and their performance is directly related to how well the loss is minimized, this minimization is a key challenge, which involves both computational and mathematical difficulties.

<!-- ZH -->
3.1 损失函数

<!-- EN -->
3.1 Losses

<!-- ZH -->
公式 1.1 中的均方误差示例是用于预测连续值的标准损失函数。对于密度建模，标准损失函数是数据的可能性。如果（x;w）被解释为归一化的对数概率或对数密度，则损失函数与其在训练样本上的值之和相反，这对应于数据集的可能性。

<!-- EN -->
The example of the mean squared error from Equation 1.1 is a standard loss for predicting a continuous value. For density modeling, the standard loss is the likelihood of the data. If(x;w) is to be interpreted as a normalized log-probability or logdensity, the loss is the opposite of the sum of its values over training samples, which corresponds to the likelihood of the data-set.

<!-- ZH -->
交叉熵 对于分类，通常的策略是模型的输出是一个向量，每个 y 类有一个分量 f(x;w)，解释为非归一化概率的 y 对数或 logit。使用 X 为输入信号，Y 为要预测的类别，我们可以根据 f 计算后验概率的估计：expf(x;w)

<!-- EN -->
Cross-entropy For classification, the usual strategy is that the output of the model is a vector with one component f(x;w) per class y, interpreted as the y logarithm of a non-normalized probability, or logit. With X the input signal and Y the class to predict, we can then compute from f an estimate of the posterior probabiliities: expf(x;w)

<!-- ZH -->
y ˆ P P(Y = y | X = x) =. expf(x;w) z z 该表达式通常称为 logits 的 softmax，或更准确地说，称为 softargmax。为了与这种解释保持一致，应该训练模型以最大化真实类别的概率，从而最小化交叉熵，表示为： N X 1 ˆ ℒ (w) = − logP(Y = y | X = x )

<!-- EN -->
y ˆ P P(Y = y | X = x) =. expf(x;w) z z This expression is generally called the softmax, or more adequately, the softargmax, of the logits. To be consistent with this interpretation, the model should be trained to maximize the probability of the true classes, hence to minimize the cross-entropy, expressed as: N X 1 ˆ ℒ (w) = − logP(Y = y | X = x )

<!-- ZH -->
ce n N n=1 N X 1 expf(x;w) n y n = −log P。 N expf(x;w) n z z n=1 | {z } L (f(x;w),y ) ce n 对比损失函数 在某些设置中，即使要预测的值是连续的，监督也会采取排序约束的形式。这种情况的典型领域是度量学习，其目标是学习样本之间距离的度量，使得来自某个语义类别的样本 x a 比来自另一类别的任何样本 b x 更接近同一类别的任何样本 x。例如，x 和 x c a b 可以是某个人的两张照片，x a c 可以是其他人的照片。

<!-- EN -->
ce n N n=1 N X 1 expf(x;w) n y n = −log P. N expf(x;w) n z z n=1 | {z } L (f(x;w),y ) ce n Contrastive loss In certain setups, even though the value to be predicted is continuous, the supervision takes the form of ranking constraints. The typical domain where this is the case is metric learning, where the objective is to learn a measure of distance between samples such that a sample x a from a certain semantic class is closer to any sample x of the same class than to any sample b x from another class. For instance, x and x c a b can be two pictures of a certain person, and x a c picture of someone else.

<!-- ZH -->
这种情况的标准方法是最小化对比损失函数，在这种情况下，例如，三元组 (x,x ) 的总和，例如 a b c y = y ̸= y， a b c max(0,1−f(x,x;w) +f(x,x;w))。 a c a b 该量严格为正，除非 f(x,x;w) ≥ 1 +f(x,x;w)。

<!-- EN -->
The standard approach for such cases is to minimize a contrastive loss, in that case, for instance, the sum over triplets (x,x ), such a b c that y = y ̸= y, of a b c max(0,1−f(x,x;w) +f(x,x;w)). a c a b This quantity will be strictly positive unless f(x,x;w) ≥ 1 +f(x,x;w).

<!-- ZH -->
a c a b 设计损失函数 通常，训练期间最小化的损失函数并不是最终想要优化的实际数量，而是更容易找到最佳模型参数的代理。例如，交叉熵是分类的标准损失函数，尽管实际的性能衡量标准是分类错误率，因为后者没有信息梯度，这是我们将在第 3.3 节中看到的关键要求。

<!-- EN -->
a c a b Engineering the loss Usually, the loss minimized during training is not the actual quantity one wants to optimize ultimately, but a proxy for which finding the best model parameters is easier. For instance, crossentropy is the standard loss for classification, even though the actual performance measure is a classification error rate, because the latter has no informative gradient, a key requirement as we will see in § 3.3.

<!-- ZH -->
还可以在损失函数中添加取决于模型本身的可训练参数的项，以支持某些配置。例如，权重衰减正则化包括向损失函数添加与参数平方和成比例的项。这可以解释为参数具有高斯贝叶斯先验，这有利于较小的值，从而减少数据的影响。这会降低训练集上的性能，但会缩小训练性能与新的、未见过的数据上的性能之间的差距。

<!-- EN -->
It is also possible to add terms to the loss that depend on the trainable parameters of the model themselves to favor certain configurations. The weight decay regularization, for instance, consists of adding to the loss a term proportional to the sum of the squared parameters. This can be interpreted as having a Gaussian Bayesian prior on the parameters, which favors smaller values and thereby reduces the influence of the data. This degrades performance on the training set, but reduces the gap between the performance in training and that on new, unseen data.

<!-- ZH -->
3.2 自回归模型

<!-- EN -->
3.2 Autoregressive models

<!-- ZH -->
一类关键方法，特别是用于处理自然语言处理和计算机视觉中的离散序列，是自回归模型，概率的链式法则此类模型使用概率论中的链式法则： P(X = x,X = x,...,X = x ) = 1 2 T P(X = x )

<!-- EN -->
A key class of methods, particularly for dealing with discrete sequences in natural language processing and computer vision, are the autoregressive models, The chain rule for probabilities Such models put to use the chain rule from probability theory: P(X = x,X = x,...,X = x ) = 1 2 T P(X = x )

<!-- ZH -->
1 ×P(X = x | X = x ) 2 1... ×P(X = x | X = x,...,X = x )。 T 1 T−1 T−1 尽管这种分解对于任何类型的随机序列都有效，但当感兴趣的信号是来自有限词汇表 {1,...K} 的标记序列时，它特别有效。

<!-- EN -->
1 ×P(X = x | X = x ) 2 1... ×P(X = x | X = x,...,X = x ). T 1 T−1 T−1 Although this decomposition is valid for a random sequence of any type, it is particularly efficient when the signal of interest is a sequence of tokens from a finite vocabulary {1,...K}.

<!-- ZH -->
按照附加标记 ∅ 代表“未知”量的约定，我们可以将事件 {X = x,...,X = x } 表示为 1 t 向量 (x,...,x,∅,...,∅)。 1 t 然后，模型 T K f: {∅,1,...,K} → R，给定这样的输入，计算对应于 t ^ P(X | X = x,...,X = x ), t 1 t−1 t−1 的 K 个 logits 的向量 l，t 1 t−1 t−1 允许在给定先前的标记的情况下对一个标记进行采样。

<!-- EN -->
With the convention that the additional token ∅ stands for an “unknown” quantity, we can represent the event {X = x,...,X = x } as the 1 t vector (x,...,x,∅,...,∅). 1 t Then, a model T K f: {∅,1,...,K} → R which, given such an input, computes a vector l of K logits corresponding to t ˆ P(X | X = x,...,X = x ), t 1 t−1 t−1 allows to sample one token given the previous ones.

<!-- ZH -->
链式法则确保通过对 T 个令牌 x 进行采样，在给定先前采样的 x,...,x 的情况下一次一个，我们得到一个遵循 1 t−1 联合分布的序列。这是一个自回归生成模型。训练这样的模型可以通过最小化交叉熵损失函数 L f(x,...,x,∅,...,∅;w),x, ce 1 t−1 t 的训练序列和时间步长之和来完成，这在形式上相当于最大化真实 x s 的可能性。

<!-- EN -->
The chain rule ensures that by sampling T tokens x, one at a time given the previously samt pled x,...,x, we get a sequence that follows 1 t−1 the joint distribution. This is an autoregressive generative model. Training such a model can be done by minimizing the sum across training sequences and time steps of the cross-entropy loss  L f(x,...,x,∅,...,∅;w),x, ce 1 t−1 t which is formally equivalent to maximizing the likelihood of the true x s.

<!-- ZH -->
传统监测的值不是交叉熵本身，而是困惑度，其定义为交叉熵的指数。它对应于具有相同熵的均匀分布的值的数量，这通常更容易解释。

<!-- EN -->
t The value that is classically monitored is not the cross-entropy itself, but the perplexity, which is defined as the exponential of the cross-entropy. It corresponds to the number of values of a uniform distribution with the same entropy, which is generally more interpretable.

<!-- ZH -->
l...l 1 2 3 T−1 T f x...x 1 2 T−2 T−1

<!-- EN -->
l... l 1 2 3 T−1 T f x... x 1 2 T−2 T−1

<!-- ZH -->
图 3.1：自回归模型 f 是因果模型，如果 a

<!-- EN -->
Figure 3.1: An autoregressive model f, is causal if a

<!-- ZH -->
仅当 s > t 时，输入序列的时间步 x 才会调制预测的 logits l，如蓝色 s 箭头所示。这允许在训练期间一次性计算所有时间步的分布。然而，在采样期间，l 和 x 是按顺序计算的，t 后者与前者一起采样，如红色箭头所示。

<!-- EN -->
time step x of the input sequence modulates the pret dicted logits l only if s > t, as depicted by the blue s arrows. This allows computing the distributions at all the time steps in one pass during training. During sampling, however, thel andx are computed sequentially, t the latter sampled with the former, as depicted by the red arrows.

<!-- ZH -->
因果模型 我们刚刚描述的训练过程需要每个 t 不同的输入，并且针对 t < t 完成的大部分计算将针对 ′ t 重复。这是极其低效的，因为 T 通常是数百或数千的量级。

<!-- EN -->
Causal models The training procedure we just described requires a different input for each t, and the bulk ′ of the computation done for t < t is repeated for ′ t. This is extremely inefficient since T is often of the order of hundreds or thousands.

<!-- ZH -->
解决这个问题的标准策略是设计一个模型 f 一次性预测 logits l,...,l 的所有向量，即：

<!-- EN -->
The standard strategy to address this issue is to design a model f that predicts all the vectors of logits l,...,l at once, that is:

<!-- ZH -->
1 T

<!-- EN -->
1 T

<!-- ZH -->
T×K f: {1,...,K} → R，但具有计算结构，使得 x 的计算逻辑 l 仅取决于 t 个输入值 x,...,x。 1 t−1 这样的模型称为因果模型，因为在时间序列的情况下，它对应于不让未来影响过去，如图 3.1 所示。

<!-- EN -->
T×K f: {1,...,K} → R, but with a computational structure such that the computed logits l for x depend only on the t input values x,...,x. 1 t−1 Such a model is called causal, since it corresponds, in the case of temporal series, to not letting the future influence the past, as illustrated in Figure 3.1.

<!-- ZH -->
结果是，如果输入仅在该位置之前可用，则每个位置的输出都是将获得的输出。在训练期间，它允许计算完整序列的输出，并最大化同一序列的所有标记的预测概率，这又可以归结为最小化每个标记交叉熵的总和。

<!-- EN -->
The consequence is that the output at every position is the one that would be obtained if the input were only available up to before that position. During training, it allows one to compute the output for a full sequence and to maximize the predicted probabilities of all the tokens of that same sequence, which again boils down to minimizing the sum of the per-token cross-entropy.

<!-- ZH -->
请注意，为了简单起见，我们将 f 定义为对固定长度 T 的序列进行操作。然而，实践中使用的模型（例如我们将在第 5.3 节中看到的转换器）能够处理任意长度的序列。

<!-- EN -->
Note that, for the sake of simplicity, we have defined f as operating on sequences of a fixed length T. However, models used in practice, such as the transformers we will see in § 5.3, are able to process sequences of arbitrary length.

<!-- ZH -->
分词器处理自然语言时的一个重要技术细节是，可以通过多种方式来表示标记，范围从单个符号的最精细粒度到整个单词。与令牌表示的转换是通过称为令牌生成器的单独算法来执行的。

<!-- EN -->
Tokenizer One important technical detail when dealing with natural languages is that the representation as tokens can be done in multiple ways, ranging from the finest granularity of individual symbols to entire words. The conversion to and from the token representation is carried out by a separate algorithm called a tokenizer.

<!-- ZH -->
标准方法是字节对编码 (BPE) [Sennrich et al., 2015]，它通过分层合并字符组来构造标记，尝试获取代表不同长度但频率相似的单词片段的标记，将标记分配给长的频繁片段以及罕见的单个符号。

<!-- EN -->
A standard method is the Byte Pair Encoding (BPE) [Sennrich et al., 2015] that constructs tokens by hierarchically merging groups of characters, trying to get tokens that represent fragments of words of various lengths but of similar frequencies, allocating tokens to long frequent fragments as well as to rare individual symbols.

<!-- ZH -->
3.3 梯度下降

<!-- EN -->
3.3 Gradient descent

<!-- ZH -->
除了在第 1.2 节中看到的线性回归 * 等特定情况外，最优参数 w 没有闭合形式的表达式。在一般情况下，最小化函数的选择工具是梯度下降。它首先使用随机 w 初始化参数，然后通过迭代梯度步骤将估计值提高 0，每个梯度步骤包括计算损失函数相对于参数的梯度，并减去其中的一小部分：w = w −η∇ℒ (w )。 (3.1)

<!-- EN -->
Except in specific cases like the linear regression ∗ we saw in § 1.2, the optimal parameters w do not have a closed-form expression. In the general case, the tool of choice to minimize a function is gradient descent. It starts by initializing the parameters with a random w, and then improves 0 this estimate by iterating gradient steps, each consisting of computing the gradient of the loss with respect to the parameters, and subtracting a fraction of it: w = w −η∇ℒ (w ). (3.1)

<!-- ZH -->
n+1 n |w n 此过程相当于将当前估计值朝局部最大减小 ℒ(w) 的方向移动一点，如图 3.2 所示。学习率 超参数 η 称为学习率。它是一个正值，可调节最小化完成的速度，必须谨慎选择。

<!-- EN -->
n+1 n |w n This procedure corresponds to moving the current estimate a bit in the direction that locally decreases ℒ(w) maximally, as illustrated in Figure 3.2. Learning rate The hyper-parameter η is called the learning rate. It is a positive value that modulates how quickly the minimization is done, and must be chosen carefully.

<!-- ZH -->
如果太小，优化最多会很慢，并且可能会过早陷入局部最小值。如果太大，优化可能会 w ℒ(w) w

<!-- EN -->
If it is too small, the optimization will be slow at best, and may be trapped in a local miniimum early. If it is too large, the optimization may w ℒ(w) w

<!-- ZH -->
图 3.2：在每个点 w，梯度 ∇ℒ (w) 为

<!-- EN -->
Figure 3.2: At every point w, the gradient ∇ℒ (w) is

<!-- ZH -->
|w 沿使 ℒ 增加最大化的方向，与水平曲线正交（上）。梯度下降通过在每一步减去梯度的一小部分来迭代地最小化 ℒ(w)，从而产生遵循最陡下降的轨迹（底部）。

<!-- EN -->
|w in the direction that maximizes the increase of ℒ, orthogonal to the level curves (top). The gradient descent minimizes ℒ(w) iteratively by subtracting a fraction of the gradient at every step, resulting in a trajectory that follows the steepest descent (bottom).

<!-- ZH -->
在一个良好的最小值附近反弹，并且永远不会下降到它。正如我们将在第 3.6 节中看到的，它可以取决于迭代次数 n。随机梯度下降 实践中使用的所有损失函数都可以表示为每小组样本或每个样本的平均损失函数，例如： N X 1 ℒ(w) = 𝓁 (w), n N n=1 其中 𝓁 (w) = L(f(x;w),y ) 对于某些 L，则梯度 n 为： N X 1 ∇ℒ (w) = ∇𝓁 （w）。 (3.2)

<!-- EN -->
bounce around a good minimum and never descend into it. As we will see in § 3.6, it can depend on the iteration number n. Stochastic Gradient Descent All the losses used in practice can be expressed as an average of a loss per small group of samples, or per sample such as: N X 1 ℒ(w) = 𝓁 (w), n N n=1 where 𝓁 (w) = L(f(x;w),y ) for some L, and n the gradient is then: N X 1 ∇ℒ (w) = ∇𝓁 (w). (3.2)

<!-- ZH -->
|w n|w N n=1 由此产生的梯度下降将精确计算公式 3.2 中的总和，这通常计算量很大，然后根据公式 3.1 更新参数。然而，在合理的可交换性假设下，例如，如果样本已被正确洗牌，则方程 3.2 的任何部分和都是总和的无偏估计，尽管有噪声。因此，从部分和更新参数相当于在相同的计算预算下执行更多的梯度步骤，并且梯度估计的噪声更大。由于数据的冗余，这恰好是一种更有效的策略。

<!-- EN -->
|w n|w N n=1 The resulting gradient descent would compute exactly the sum in Equation 3.2, which is usually computationally heavy, and then update the parameters according to Equation 3.1. However, under reasonable assumptions of exchangeability, for instance, if the samples have been properly shuffled, any partial sum of Equation 3.2 is an unbiased estimator of the full sum, albeit noisy. So, updating the parameters from partial sums corresponds to doing more gradient steps for the same computational budget, with noisier estimates of the gradient. Due to the redundancy in the data, this happens to be a far more efficient strategy.

<!-- ZH -->
我们在第 2.1 节中看到，处理一批足够小以适合计算设备内存的样本通常与处理单个样本一样快。因此，标准方法是将全套 𝒟 分成批次，并根据每个批次计算的梯度估计来更新参数。这称为小批量随机梯度下降，简称随机梯度下降（SGD）。

<!-- EN -->
We saw in § 2.1 that processing a batch of samples small enough to fit in the computing device’s memory is generally as fast as processing a single one. Hence, the standard approach is to split the full set 𝒟 into batches, and to update the parameters from the estimate of the gradient computed from each. This is called mini-batch stochastic gradient descent, or stochastic gradient descent (SGD) for short.

<!-- ZH -->
值得注意的是，这个过程是极其渐进的，并且小批量和梯度步骤的数量通常为数百万量级。与许多算法一样，直觉在高维度上会崩溃，尽管这个过程看起来很容易陷入局部最小值，但实际上，由于参数数量、模型设计和数据的随机性，其效率远远高于人们的预期。

<!-- EN -->
It is important to note that this process is extremely gradual, and that the number of minibatches and gradient steps are typically of the order of several million. As with many algorithms, intuition breaks down in high dimensions, and although it may seem that this procedure would be easily trapped in a local minimum, in reality, due to the number of parameters, the design of the models, and the stochasticity of the data, its efficiency is far greater than one might expect.

<!-- ZH -->
人们已经提出了该标准策略的许多变体。最受欢迎的是 Adam [Kingma 和 Ba，2014]，它不断运行梯度每个分量的均值和方差的估计，并自动对它们进行归一化，避免了缩放问题和模型不同部分的不同训练速度。

<!-- EN -->
Plenty of variations of this standard strategy have been proposed. The most popular one is Adam [Kingma and Ba, 2014], which keeps running estimates of the mean and variance of each component of the gradient, and normalizes them automatically, avoiding scaling issues and different training speeds in different parts of a model.

<!-- ZH -->
3.4 反向传播

<!-- EN -->
3.4 Backpropagation

<!-- ZH -->
使用辐射下降需要一种技术手段来计算 ∇𝓁 (w)，其中 |w 𝓁 = L(f(x;w);y)。鉴于f和L都是标准张量运算的组合，对于任何数学表达式，微分学的链式法则允许我们得到它的表达式。

<!-- EN -->
Usingradient descent requires a technical means to compute ∇𝓁 (w) where |w 𝓁 = L(f(x;w);y). Given that f and L are both compositions of standard tensor operations, as for any mathematical expression, the chain rule from differential calculus allows us to get an expression of it.

<!-- ZH -->
为了使符号更简单，我们不会指定计算梯度的点，因为上下文已经很清楚了。 (d) f (·;w ) d (d−1) (d) x ×J (d) f |x ∇𝓁 ∇𝓁 (d−1) (d) |x |x ×J (d) f |w ∇𝓁 |w d (D) (1)

<!-- EN -->
For the sake of making notation lighter, we will not specify at which point gradients are computed, since the context makes it clear. (d) f (·;w ) d (d−1) (d) x ×J (d) f |x ∇𝓁 ∇𝓁 (d−1) (d) |x |x ×J (d) f |w ∇𝓁 |w d (D) (1)

<!-- ZH -->
图 3.3：给定一个模型 f =f ◦ ··· ◦f ，

<!-- EN -->
Figure 3.3: Given a model f =f ◦ ··· ◦f , the

<!-- ZH -->
(d) (d) 前向传递按顺序计算 f 的输出 x（顶部，黑色）。向后传递通过将它们乘以雅可比行列式，向后计算相对于激活 x（底部，蓝色）和参数 w（底部，红色）d 的损失函数的 (d) 梯度。

<!-- EN -->
(d) (d) forward pass computes the outputs x of the f in order (top, black). The backward pass computes the (d) gradients of the loss with respect to the activations x (bottom, blue) and the parameters w (bottom, red) d backward by multiplying them by the Jacobians.

<!-- ZH -->
前向和后向传递 考虑映射组合的简单情况： (D) (D−1) (1) f = f ◦f ◦ ··· ◦f。 (x;w) 的输出可以通过 start- (0) 计算 x = x 并迭代应用： (d) (d) (d−1)

<!-- EN -->
Forward and backward passes Consider the simple case of a composition of mappings: (D) (D−1) (1) f = f ◦f ◦ ··· ◦f. The output of(x;w) can be computed by start- (0) ing with x = x and applying iteratively:   (d) (d) (d−1)

<!-- ZH -->
x = f x;w, d (D) 其中 x 作为最终值。这些中间结果 x 的各个标量值传统上称为神经元激活的激活，值 D 是模型的深度，个体 (d)

<!-- EN -->
x = f x;w, d (D) with x as the final value. The individual scalar values of these interme- (d) diate results x are traditionally called activations in reference to neuron activations, the value D is the depth of the model, the individual (d)

<!-- ZH -->
映射 f 被称为层，正如我们将在第 4.1 节中看到的，它们的顺序评估是前向传递（参见图 3.3，顶部）。相反，损失函数 (d−1) |x (d−1) (d−1) 相对于 的输出 x 的梯度 ∇𝓁 是梯度 ∇𝓁 相对于 (d) 的乘积

<!-- EN -->
mappings f are referred to as layers, as we will see in § 4.1, and their sequential evaluation is the forward pass (see Figure 3.3, top). Conversely, the gradient ∇𝓁 of the loss (d−1) |x (d−1) (d−1) with respect to the output x of is the product of the gradient ∇𝓁 with respect (d)

<!-- ZH -->
|x (d) 的输出乘以相对于其变量 (d−1) f |x x 的雅可比行列式 (d−1) J。因此，所有 f 的输出 (d) 的梯度可以从 ∇𝓁 = ∇L 开始向后递归计算。

<!-- EN -->
|x (d) to the output of multiplied by the Jacobian (d−1) J of with respect to its variable (d−1) f |x x. Thus, the gradients with respect to the out- (d) puts of all the f s can be computed recursively backward, starting with ∇𝓁 = ∇L.

<!-- ZH -->
(D) |x |x 我们感兴趣的训练梯度，即 ∇𝓁，是相对于参数 (d) f |w eters 的输出乘以 Ja- (d) cobian J 的相对 |w d (d) spect 的梯度。这种针对中间激活的梯度的迭代计算，与针对各层参数的梯度的迭代计算相结合，就是向后传递（见图 3.3，底部）。这种计算与梯度下降过程的结合称为反向传播。

<!-- EN -->
(D) |x |x And the gradient that we are interested in for training, that is ∇𝓁, is the gradient with re- |w d (d) spect to the output of multiplied by the Ja- (d) cobian J of with respect to the param- (d) f |w eters. This iterative computation of the gradients with respect to the intermediate activations, combined with that of the gradients with respect to the layers’ parameters, is the backward pass (see Figure 3.3, bottom). The combination of this computation with the procedure of gradient descent is called backpropagation.

<!-- ZH -->
实际上，前向和后向传递的实现细节对程序员是隐藏的。深度学习框架能够自动构建计算梯度的操作序列。一个特别方便的算法是 Autograd

<!-- EN -->
In practice, the implementation details of the forward and backward passes are hidden from programmers. Deep learning frameworks are able to automatically construct the sequence of operations to compute gradients. A particularly convenient algorithm is Autograd

<!-- ZH -->
[Baydin et al., 2015], which tracks tensor opera-

<!-- EN -->
[Baydin et al., 2015], which tracks tensor opera-

<!-- ZH -->
系统蒸发散并动态构建梯度运算符的组合。因此，操作张量的命令式编程可以自动计算任何量相对于任何其他量的梯度。

<!-- EN -->
tions and builds, on the fly, the combination of operators for gradients. Thanks to this, a piece of imperative programming that manipulates tensors can automatically compute the gradient of any quantity with respect to any other.

<!-- ZH -->
资源使用 关于计算成本，正如我们将看到的，大部分计算进入线性运算，每个运算需要一个矩阵乘积用于前向传递，两个矩阵乘积用于后向传递的雅可比行列式乘积，使得后者的成本大约是前者的两倍。

<!-- EN -->
Resource usage Regarding the computational cost, as we will see, the bulk of the computation goes into linear operations, each requiring one matrix product for the forward pass and two for the products by the Jacobians for the backward pass, making the latter roughly twice as costly as the former.

<!-- ZH -->
推理过程中的内存需求大致等于要求最高的单个层的内存需求。然而，对于训练来说，后向传递需要保持前向传递期间计算的激活来计算雅可比行列式，这会导致内存使用量与模型深度成比例增长。存在通过依赖可逆层来交换内存使用量以换取计算的技术

<!-- EN -->
The memory requirement during inference is roughly equal to that of the most demanding individual layer. For training, however, the backward pass requires keeping the activations computed during the forward pass to compute the Jacobians, which results in a memory usage that grows proportionally to the model’s depth. Techniques exist to trade the memory usage for computation by either relying on reversible layers

<!-- ZH -->
[Gomez et al., 2017], or using checkpointing,

<!-- EN -->
[Gomez et al., 2017], or using checkpointing,

<!-- ZH -->
其中包括仅存储某些层的激活，并在向后传递期间通过部分向前传递动态重新计算其他层 [Chen et al., 2016]。梯度消失训练大型网络时的一个关键历史问题是，当梯度通过算子向后传播时，它可能会按乘法因子缩放，因此当它遍历许多层时会呈指数减少或增加。防止其爆炸的标准方法是梯度范数裁剪，其中包括重新缩放梯度以将其范数设置为固定阈值（如果梯度高于该阈值）[Pascanu et al., 2013]。

<!-- EN -->
which consists of storing activations for some layers only and recomputing the others on the fly with partial forward passes during the backward pass [Chen et al., 2016]. Vanishing gradient A key historical issue when training a large network is that when the gradient propagates backwards through an operator, it may be scaled by a multiplicative factor, and consequently decrease or increase exponentially when it traverses many layers. A standard method to prevent it from exploding is gradient norm clipping, which consists of re-scaling the gradient to set its norm to a fixed threshold if it is above it [Pascanu et al., 2013].

<!-- ZH -->
当梯度呈指数下降时，这称为梯度消失，它可能使训练变得不可能，或者以较温和的形式，导致模型的不同部分以不同的速度更新，从而降低它们的相互适应能力[Glorot and Bengio, 2010]。

<!-- EN -->
When the gradient decreases exponentially, this is called the vanishing gradient, and it may make the training impossible, or, in its milder form, cause different parts of the model to be updated at different speeds, degrading their coadaptation [Glorot and Bengio, 2010].

<!-- ZH -->
正如我们将在第 4 章中看到的，已经开发了多种技术来防止这种情况发生，这反映了对深度学习的成功至关重要的观点的变化：不再尝试改进通用优化方法，而是将精力转移到对模型本身进行设计以使其可优化。

<!-- EN -->
As we will see in Chapter 4, multiple techniques have been developed to prevent this from happening, reflecting a change in perspective that was crucial to the success of deep-learning: instead of trying to improve generic optimization methods, the effort shifted to engineering the models themselves to make them optimizable.

<!-- ZH -->
3.5 深度的价值

<!-- EN -->
3.5 The value of depth

<!-- ZH -->
正如术语“深度学习”所示，有用的模型通常是一长串映射的组合。用梯度下降训练它们会导致映射的复杂的共同适应，即使这个过程是渐进的和局部的。

<!-- EN -->
As the term “deep learning” indicates, useful models are generally compositions of long series of mappings. Training them with gradient descent results in a sophisticated co-adaptation of the mappings, even though this procedure is gradual and local.

<!-- ZH -->
我们可以用一个简单的 2 模型 R → R 来说明这种行为，该模型组合了八层，每层将其输入乘以 2×2 矩阵，并对每个组件应用 Tanh，最后是线性分类器。这是我们将在第 5.1 节中看到的标准多层感知器的简化版本。

<!-- EN -->
We can illustrate this behavior with a simple 2 model R → R that combines eight layers, each multiplying its input by a 2×2 matrix and applying Tanh per component, with a final linear classifier. This is a simplified version of the standard Multi-Layer Perceptron that we will see in § 5.1.

<!-- ZH -->
如果我们在玩具二元分类任务上使用 SGD 和交叉熵训练该模型（图 3.4，左上），矩阵会共同适应使空间变形，直到分类正确，这意味着数据在最终仿射操作之前已线性可分（图 3.4，右下）。

<!-- EN -->
If we train this model with SGD and cross-entropy on a toy binary classification task (Figure 3.4, top left), the matrices co-adapt to deform the space until the classification is correct, which implies that the data have been made linearly separable before the final affine operation (Figure 3.4, bottom right).

<!-- ZH -->
这样的例子让我们一睹深度模型可以实现的目标；然而，由于要处理的信号和内部表示的维度都很低，它在一定程度上具有误导性。这里一切都保持为二维，因为 d = 0 d = 1 d = 2 d = 3 d = 4 d = 5 d = 6 d = 7 d = 8

<!-- EN -->
Such an example gives a glimpse of what a deep model can achieve; however, it is partially misleading due to the low dimension of both the signal to process and the internal representations. Everything is kept in 2D here for the sake of d = 0 d = 1 d = 2 d = 3 d = 4 d = 5 d = 6 d = 7 d = 8

<!-- ZH -->
图 3.4：每张图都显示了变形

<!-- EN -->
Figure 3.4: Each plot shows the deformation of the

<!-- ZH -->
从模型本身的输入（左上）开始，经过 d 层处理后，R 中的训练 2 个点的定位。最后一张图（右下）中的斜线显示了最终的仿射决策。

<!-- EN -->
space and the resulting positioning of the training 2 points in R after d layers of processing, starting with the input to the model itself (top left). The oblique line in the last plot (bottom right) shows the final affine decision.

<!-- ZH -->
可视化，而真实模型利用高维表示，特别是通过提供许多自由度来促进优化。二十年来积累的经验证据表明，跨应用领域的最先进性能需要具有数十层的模型，例如残差网络（参见第 5.2 节）或 Transformer（参见第 5.3 节）。

<!-- EN -->
visualization, while real models take advantage of representations in high dimensions, which, in particular, facilitates the optimization by providing many degrees of freedom. Empirical evidence accumulated over twenty years demonstrates that state-of-the-art performance across application domains necessitates models with tens of layers, such as residual networks (see § 5.2) or Transformers (see § 5.3).

<!-- ZH -->
理论结果表明，对于固定的计算预算或参数数量，增加深度会导致生成的映射更加复杂[Telgarsky，2016]。

<!-- EN -->
Theoretical results show that, for a fixed computational budget or number of parameters, increasing the depth leads to a greater complexity of the resulting mapping [Telgarsky, 2016].

<!-- ZH -->
3.6 训练协议

<!-- EN -->
3.6 Training protocols

<!-- ZH -->
训练深度网络需要定义一个协议来充分利用计算和数据，并确保新数据上的性能良好。正如我们在第 1.3 节中看到的，训练样本的性能可能会产生误导，因此在最简单的设置中，至少需要两组样本：一组是训练集，用于优化模型参数，另一组是测试集，用于评估训练模型的性能。

<!-- EN -->
Training a deep network requires defining a protocol to make the most of computation and data, and to ensure that performance will be good on new data. As we saw in § 1.3, the performance on the training samples may be misleading, so in the simplest setup one needs at least two sets of samples: one is a training set, used to optimize the model parameters, and the other is a test set, to evaluate the performance of the trained model.

<!-- ZH -->
此外，通常还有一些超参数需要适应，特别是那些与模型架构、学习率和损失函数中的正则化项相关的参数。在这种情况下，需要一个与训练集和测试集都不相交的验证集来评估最佳配置。

<!-- EN -->
Additionally, there are usually hyper-parameters to adapt, in particular, those related to the model architecture, the learning rate, and the regularization terms in the loss. In that case, one needs a valiidation set that is disjoint from both the training and test sets to assess the best configuration.

<!-- ZH -->
完整的训练通常被分解为 epoch，每个 epoch 对应于所有训练样例一次。损失函数的通常动态是，只要优化运行，训练损失函数就会减少，而验证损失函数可能会在一定数量的 epoch 后达到最小值，然后开始增加，反映了过度拟合状况，如 Overfitting Loss Validation Training Number of epochs

<!-- EN -->
The full training is usually decomposed into epochs, each of which corresponds to going through all the training examples once. The usual dynamic of the losses is that the training loss decreases as long as the optimization runs, while the validation loss may reach a minimum after a certain number of epochs and then start to increase, reflecting an overfitting regime, as Overfitting Loss Validation Training Number of epochs

<!-- ZH -->
图 3.5：随着训练的进行，模型的性能

<!-- EN -->
Figure 3.5: As training progresses, a model’s perfor-

<!-- ZH -->
通常通过损失函数来监控曼斯。训练损失函数是驱动优化过程并下降的损失函数，而验证损失函数是在另一组示例上估计的，以评估模型的过度拟合。当模型开始考虑特定于当前训练集的随机结构时，就会出现过度拟合，导致验证损失函数开始增加。

<!-- EN -->
mance is usually monitored through losses. The training loss is the one driving the optimization process and goes down, while the validation loss is estimated on an other set of examples to assess the overfitting of the model. Overfitting appears when the model starts to take into account random structures specific to the training set at hand, resulting in the validation loss starting to increase.

<!-- ZH -->
§ 1.3 中介绍并如图 3.5 所示。矛盾的是，尽管它们由于其容量而应该遭受严重的过度拟合，但大型模型通常会随着训练的进展而不断改进。这可能是由于当训练集上的性能接近完美时，模型的归纳偏差成为优化的主要驱动力 [Belkin et al., 2018]。

<!-- EN -->
introduced in § 1.3 and illustrated in Figure 3.5. Paradoxically, although they should suffer from severe overfitting due to their capacity, large models usually continue to improve as training progresses. This may be due to the inductive bias of the model becoming the main driver of optimization when performance is near perfect on the training set [Belkin et al., 2018].

<!-- ZH -->
一个重要的设计选择是训练期间的学习率计划，即指定梯度下降每次迭代时的学习率值。一般策略是，学习率最初应该很大，以避免优化过早陷入不良的局部最小值，并且学习率应该变小，以便优化的参数值不会反弹并在损失函数景观的窄谷中达到良好的最小值。

<!-- EN -->
An important design choice is the learning rate schedule during training, that is, the specification of the value of the learning rate at each iteration of the gradient descent. The general policy is that the learning rate should be initially large to avoid having the optimization being trapped in a bad local minimum early, and that it should get smaller so that the optimized parameter values do not bounce around and reach a good minimum in a narrow valley of the loss landscape.

<!-- ZH -->
非常大的模型的训练可能需要在数千个强大的 GPU 上花费数月的时间，并且需要花费数百万美元的财务成本。在这种规模下，训练可能涉及许多人工干预，特别是通过损失函数演化的动态来进行干预。

<!-- EN -->
The training of very large models may take months on thousands of powerful GPUs and have a financial cost of several million dollars. At this scale, the training may involve many manual interventions, informed, in particular, by the dynamics of the loss evolution.

<!-- ZH -->
微调将已经训练好的模型适应新任务（称为下游任务）通常是有益的。这可能是因为原始任务的数据量充足，而下游任务的数据量有限，并且这两个任务具有足够的相似性，为第一个任务学习的统计结构为第二个任务提供了良好的归纳偏差。它还可以通过重用现有模型中编码的模式来限制训练成本。

<!-- EN -->
Fine-tuning It is often beneficial to adapt an already trained model to a new task, referred to as a downstream task. It can be because the amount of data for the original task is plentiful, while they are limited for the downstream task, and the two tasks share enough similarities that statistical structures learned for the first provide a good inductive bias for the second. It can also be to limit the training cost by reusing the patterns encoded in an existing model.

<!-- ZH -->
通过微调来使预训练模型适应特定任务，这是下游任务的标准训练过程，但它是从预训练模型开始，而不是使用随机初始化。

<!-- EN -->
Adapting a pre-trained model to a specific task is achieved with fine-tuning, which is a standard training procedure for the downstream task, but which starts from the pre-trained model instead of using a random initialization.

<!-- ZH -->
这是大多数计算机视觉应用程序的主要策略，这些应用程序通常使用在 ImageNet 上进行分类预训练的模型 [Deng et al., 2009]（参见第 6.3 节和第 6.4 节），这也是纯粹的生成式预训练大型语言模型如何重新用作类似助手的模型，能够产生交互式对话（参见第 7.1 节）。

<!-- EN -->
This is the main strategy for most computer vision applications which generally use a model pre-trained for classification on ImageNet [Deng et al., 2009] (see § 6.3 and § 6.4), and it is also how purely generative pre-trained Large Language Models are re-purposed as assistant-like models, able to produce interactive dialogues (see § 7.1).

<!-- ZH -->
我们将在第 8 章中回到处理推理中有限资源和微调的技术。

<!-- EN -->
We come back to techniques to cope with limited resources in inference and for fine-tuning in Chapter 8.

<!-- ZH -->
3.7 规模的收益

<!-- EN -->
3.7 The benefits of scale

<!-- ZH -->
经验结果的积累表明，只要模型大小相应增加，通过测试数据损失函数估计的性能就会根据显着的缩放定律随着数据量的增加而提高[Kaplan et al., 2020]（见图 3.6）。

<!-- EN -->
There is an accumulation of empirical results showing that performance, for instance, estimated through the loss on test data, improves with the amount of data according to remarkable scaling laws, as long as the model size increases correspondingly [Kaplan et al., 2020] (see Figure 3.6).

<!-- ZH -->
在数十亿样本范围内受益于这些缩放法则是可能的，部分原因在于深度模型的结构，正如我们将看到的，通过增加层数或特征维度可以任意缩放。但它们实现的计算的分布式性质以及随机梯度下降也使之成为可能，随机梯度下降一次只需要一小部分数据，并且可以处理大小比计算设备内存大几个数量级的数据集。这导致模型呈指数增长，如图 3.7 所示。

<!-- EN -->
Benefiting from these scaling laws in the multibillion sample regime is possible in part thanks to the structure of deep models which can be scaled up arbitrarily, as we will see, by increasing the number of layers or feature dimensions. But it is also made possible by the distributed nature of the computation they implement, and by the stochastic gradient descent, which requires only a fraction of the data at a time and can operate with datasets whose size is orders of magnitude greater than that of the computing device’s memory. This has resulted in an exponential growth of the models, as illustrated in Figure 3.7.

<!-- ZH -->
典型的视觉模型具有 10-1 亿个可训练参数，18-19 个参数，需要 10-10 次 FLOP 进行训练 [He et al., 2015;塞维利亚等人，2022]。语言模型具有从 1 亿到数千亿个可训练参数和重新测试损失函数计算（peta-FLOP/s-day）

<!-- EN -->
Typical vision models have 10–100 million train- 18 19 able parameters and require 10 –10 FLOPs for training [He et al., 2015; Sevilla et al., 2022]. Language models have from 100 million to hundreds of billions of trainable parameters and re- Test loss Compute (peta-FLOP/s-day)

<!-- ZH -->
测试损失函数 数据集大小（标记） 测试损失函数 参数数量

<!-- EN -->
Test loss Dataset size (tokens) Test loss Number of parameters

<!-- ZH -->
图 3.6：语言模型的测试损失函数与数量

<!-- EN -->
Figure 3.6: Test loss of a language model vs. the amount

<!-- ZH -->
以 petaflop/s-day 为单位的计算量、以标记为单位的数据集大小（即单词片段）以及以参数为单位的模型大小 [Kaplan et al., 2020]。数据集年份 Nb。图像数量 大小 ImageNet 2012 1.2M 150Gb Cityscape 2016 25K 60Gb LAION-5B 2022 5.8B 240Tb 数据集年份 Nb。书籍数量 大小 WMT-18-de-en 2018 14M 8Gb The Pile 2020 1.6B 825Gb OSCAR 2020 12B 6Tb 表 3.1：公开数据集的一些示例。

<!-- EN -->
of computation in petaflop/s-day, the dataset size in tokens, that is fragments of words, and the model size in parameters [Kaplan et al., 2020]. Dataset Year Nb. of images Size ImageNet 2012 1.2M 150Gb Cityscape 2016 25K 60Gb LAION-5B 2022 5.8B 240Tb Dataset Year Nb. of books Size WMT-18-de-en 2018 14M 8Gb The Pile 2020 1.6B 825Gb OSCAR 2020 12B 6Tb Table 3.1: Some examples of publicly available datasets.

<!-- ZH -->
等效书籍数量是每本书 250 页、2000 个字符的指示性估计。 20 23 quire10 –10 FLOPs 用于训练 [Devlin et al., 2018;布朗等人，2020；乔杜里等人，2022；塞维利亚等人，2022]。后面这些模型需要具有多个高端 GPU 的机器。

<!-- EN -->
The equivalent number of books is an indicative estimate for 250 pages of 2000 characters per book. 20 23 quire10 –10 FLOPs for training [Devlin et al., 2018; Brown et al., 2020; Chowdhery et al., 2022; Sevilla et al., 2022]. These latter models require machines with multiple high-end GPUs.

<!-- ZH -->
使用具有详细事实真相的数据集来训练这些大型模型是不可能的，这些数据集的生产成本很高，而且只能是中等大小。相反，它是通过将互联网上可用的数据与最少的管理（如果有的话）结合起来自动生成的数据集来完成的。这些集合可以结合多种模式，例如网页中的文本和图像，或视频中的声音和图像，可用于大规模监督训练。

<!-- EN -->
Training these large models is impossible using datasets with a detailed ground-truth costly to produce, which can only be of moderate size. Instead, it is done with datasets automatically produced by combining data available on the internet with minimal curation, if any. These sets may combine multiple modalities, such as text and images from web pages, or sound and images from videos, which can be used for largescale supervised training.

<!-- ZH -->
截至 2024 年，最强大的模型是 1GWh PaLM 24 10 GPT-3 LaMDA Whisper AlphaZero ViT 1MWh CLIP-ViT AlphaGo GPT-2 21 10 BERT Transformer 训练成本 (FLOP) GPT ResNet 1KWh VGG16 18 10 AlexNet GoogLeNet 2015 2020 年

<!-- EN -->
As of 2024, the most powerful models are the 1GWh PaLM 24 10 GPT-3 LaMDA Whisper AlphaZero ViT 1MWh CLIP-ViT AlphaGo GPT-2 21 10 BERT Transformer Training cost (FLOP) GPT ResNet 1KWh VGG16 18 10 AlexNet GoogLeNet 2015 2020 Year

<!-- ZH -->
图 3.7：某些模型的 FLOP 次数的训练成本

<!-- EN -->
Figure 3.7: Training costs in number of FLOP of some

<!-- ZH -->
里程碑模型 [Sevilla et al., 2023]。颜色表示应用领域：计算机视觉（蓝色）、自然语言处理（红色）或其他（黑色）。虚线对应于使用 A100s SXM 16 位精度的能耗。作为参考，2021年美国总用电量为3920TWh。

<!-- EN -->
landmark models [Sevilla et al., 2023]. The colors indicate the domains of application: Computer Vision (blue), Natural Language Processing (red), or other (black). The dashed lines correspond to the energy consumption using A100s SXM in 16-bit precision. For reference, the total electricity consumption in the US in 2021 was 3920TWh.

<!-- ZH -->
所谓的大型语言模型（LLM），我们将在第 5.3 节和第 7.1 节中看到，它是在极大的文本数据集上进行训练的（见表 3.1）。

<!-- EN -->
so-called Large Language Models (LLMs), which we will see in § 5.3 and § 7.1, trained on extremely large text datasets (see Table 3.1).
