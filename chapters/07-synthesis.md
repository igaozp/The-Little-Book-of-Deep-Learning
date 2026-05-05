# 7 生成 / 7 Synthesis

<!-- ZH -->
第 7 章 综合 与预测不同的第二类应用是综合。它包括将密度模型拟合到训练样本并提供从该模型进行采样的方法。

<!-- EN -->
Chapter 7 Synthesis A second category of applications distinct from prediction is synthesis. It consists of fitting a density model to training samples and providing means to sample from this model.

<!-- ZH -->
7.1 文本生成

<!-- EN -->
7.1 Text generation

<!-- ZH -->
文本合成的标准方法是使用基于注意力的自回归模型。 Radford 等人提出的一个非常成功的模型。

<!-- EN -->
The standard approach to text synthesis is to use an attention-based, autoregressive model. A very successful model proposed by Radford et al.

<!-- ZH -->
[2018], is the GPT which we described in § 5.3.

<!-- EN -->
[2018], is the GPT which we described in § 5.3.

<!-- ZH -->
这种架构已用于非常大的模型，例如 OpenAI 的 1750 亿参数 GPT-3 [Brown et al., 2020]。它由 96 个自注意力块组成，每个自注意力块有 96 个头，处理维度为 12,288 的标记，注意力块的 MLP 中的隐藏维度为 49,512。

<!-- EN -->
This architecture has been used for very large models, such as OpenAI’s 175-billion-parameter GPT-3 [Brown et al., 2020]. It is composed of 96 self-attention blocks, each with 96 heads, and processes tokens of dimension 12,288, with a hidden dimension of 49,512 in the MLPs of the attention blocks.

<!-- ZH -->
当这样的模型在非常大的数据集上进行训练时，就会产生大型语言模型（LLM），它表现出极其强大的属性。除了语言的句法和语法结构之外，它还必须整合非常多样化的知识，例如预测“日本的首都是”、“如果水加热到 100 摄氏度，它会变成”或“因为她的小狗生病了，简就生病了”之后的单词。

<!-- EN -->
When such a model is trained on a very large dataset, it results in a Large Language Model (LLM), which exhibits extremely powerful properties. Besides the syntactic and grammatical structure of the language, it has to integrate very diverse knowledge, e.g. to predict the word following “The capital of Japan is”, “if water is heated to 100 Celsius degrees it turns into”, or “because her puppy was sick, Jane was”.

<!-- ZH -->
这尤其能够解决少镜头预测的问题，其中只有少数训练示例可用，如图 7.1 所示。更令人惊讶的是，当给出精心设计的提示时，它可以表现出以下能力： I：我爱苹果，O：积极，I：音乐是我的激情，O：积极，I：我的工作很无聊，O：消极，I：冷冻披萨很棒，O：积极，I：我爱苹果，O：积极，I：音乐是我的激情，O：积极，I：我的工作很无聊，O：消极，I：冷冻披萨尝起来像纸板，O：消极，I：水沸腾100度，O：物理，I：二的平方根是无理数，O：数学，I：素数集合是无限的，O：数学，I：重力与质量成正比，O：物理，I：水在100度沸腾，O：物理，I：二的平方根是无理数，O：数学，I：素数集合是无限的，O：数学，I：正方形是长方形，O：数学，

<!-- EN -->
This results in particular in the ability to solve few-shot prediction, where only a handful of training examples are available, as illustrated in Figure 7.1. More surprisingly, when given a carefully crafted prompt, it can exhibit abil- I: I love apples, O: positive, I: music is my passion, O: positive, I: my job is boring, O: negative, I: frozen pizzas are awesome, O: positive, I: I love apples, O: positive, I: music is my passion, O: positive, I: my job is boring, O: negative, I: frozen pizzas taste like cardboard, O: negative, I: water boils at 100 degrees, O: physics, I: the square root of two is irrational, O: mathematics, I: the set of prime numbers is infinite, O: mathematics, I: gravity is proportional to the mass, O: physics, I: water boils at 100 degrees, O: physics, I: the square root of two is irrational, O: mathematics, I: the set of prime numbers is infinite, O: mathematics, I: squares are rectangles, O: mathematics,

<!-- ZH -->
图 7.1：120 的少样本预测示例

<!-- EN -->
Figure 7.1: Examples of few-shot prediction with a 120

<!-- ZH -->
来自 Hugging Face 的百万参数 GPT 模型。在每个示例中，句子的开头都会作为提示给出，模型会生成粗体部分。回答问题、解决问题和思维链的能力似乎与高级推理非常接近[Chowdhery et al., 2022;布贝克等人，2023]。

<!-- EN -->
million parameter GPT model from Hugging Face. In each example, the beginning of the sentence was given as a prompt, and the model generated the part in bold. ities for question answering, problem solving, and chain-of-thought that appear eerily close to high-level reasoning [Chowdhery et al., 2022; Bubeck et al., 2023].

<!-- ZH -->
由于这些卓越的功能，这些模型有时被称为基础模型

<!-- EN -->
Due to these remarkable capabilities, these models are sometimes called foundation models

<!-- ZH -->
[Bommasani et al., 2021].

<!-- EN -->
[Bommasani et al., 2021].

<!-- ZH -->
然而，即使它集成了大量的知识，这样的模型可能不足以满足实际应用，特别是在与人类用户交互时。在许多情况下，人们需要根据与助手进行的有用对话的统计数据做出响应。

<!-- EN -->
However, even though it integrates a very large body of knowledge, such a model may be inadequate for practical applications, in particular when interacting with human users. In many situations, one needs responses that follow the statistics of a helpful dialog with an assistant.

<!-- ZH -->
这与现有大型训练集的统计数据不同，后者结合了小说、百科全书、论坛消息和博客文章。这种差异可以通过微调这样的语言模型来解决（参见第 3.6 节）。当前的主导策略是人类反馈强化学习 (RLHF) [Ouyang et al., 2022]，其中包括通过要求用户编写响应或对生成的响应进行评分来创建小型标记训练集。前者可以按原样使用来微调语言模型，后者可以用于训练预测评分的奖励网络，并将其用作通过标准强化学习方法微调语言模型的目标。

<!-- EN -->
This differs from the statistics of available large training sets, which combine novels, encyclopedias, forum messages, and blog posts. This discrepancy is addressed by fine-tuning such a language model (see § 3.6). The current dominant strategy is Reinforcement Learning from Human Feedback (RLHF) [Ouyang et al., 2022], which consists of creating small labeled training sets by asking users to either write responses or provide ratings of generated responses. The former can be used as-is to finetune the language model, and the latter can be used to train a reward network that predicts the rating and use it as a target to fine-tune the language model with a standard Reinforcement Learning approach.

<!-- ZH -->
7.2 图像生成

<!-- EN -->
7.2 Image generation

<!-- ZH -->
已经开发了多种深度方法来对高维密度进行建模和采样。图像合成的强大方法依赖于扩散过程的反转。这种生成模型被错误地称为扩散模型。

<!-- EN -->
Multiple deep methods have been developed to model and sample from a high-dimensional density. A powerful approach for image synthesis relies on inverting a diffusion process. Such a generative model is referred to, somehow incorrectly, as a diffusion model.

<!-- ZH -->
该原理包括分析性地定义一个逐渐降解任何样本的过程，从而将数据的复杂且未知的密度转换为简单且众所周知的密度（例如正常密度），并训练深层架构来反转这种降解过程[Ho et al., 2020]。

<!-- EN -->
The principle consists of defining analytically a process that gradually degrades any sample, and consequently transforms the complex and unknown density of the data into a simple and well-known density such as a normal, and training a deep architecture to invert this degradation process [Ho et al., 2020].

<!-- ZH -->
给定固定的 T，扩散过程定义了一系列 T + 1 图像上的概率分布，如下所示：从 0 数据集均匀采样 x，然后顺序采样 x ∼ t+1 p(x | x ),t = 0,...,T −1，其中条件分布 p 通过分析定义，并逐渐擦除 x 中的结构。该设置应该大大降低信号 0 的质量，使得分布 p(x ) 具有可以采样的已知 T 分析形式。

<!-- EN -->
Given a fixed T, the diffusion process defines a probability distribution over series of T + 1 images as follows: sample x uniformly from the 0 dataset, and then sequentially sample x ∼ t+1 p(x | x ),t = 0,...,T −1, where the condit+1 t tional distribution p is defined analytically and such that it gradually erases the structure that was in x. The setup should degrade the signal 0 so much that the distribution p(x ) has a known T analytical form which can be sampled.

<!-- ZH -->
例如，何等人。 [2020] 将数据归一化，使其均值为 0，方差为 1，并且它们的 x T x 0

<!-- EN -->
For instance, Ho et al. [2020] normalize the data to have a mean of 0 and a variance of 1, and their x T x 0

<!-- ZH -->
图 7.2：带有去噪扩散的图像合成

<!-- EN -->
Figure 7.2: Image synthesis with denoising diffusion

<!-- ZH -->
[Ho et al., 2020]. Each sample starts as a white noise

<!-- EN -->
[Ho et al., 2020]. Each sample starts as a white noise

<!-- ZH -->
x（上），并通过迭代采样 x |x ∼𝒩 (x +f(x,t;w),σ ) 逐渐去噪。 t−1 t 扩散过程包括添加一点白噪声并将方差重新归一化为 1。此过程以指数方式降低 x 的重要性，并且 x 的密度可以快速近似为 0 t 的法线。

<!-- EN -->
x (top), and is gradually de-noised by sampling iter- T atively x |x ∼𝒩 (x +f(x,t;w),σ ). t−1 t diffusion process consists of adding a bit of white noise and re-normalizing the variance to 1. This process exponentially reduces the importance of x, and x ’s density can rapidly be approximated 0 t with a normal.

<!-- ZH -->
降噪器 f 是一种深层架构，应该建模并允许从 f(x,x,t;w) ≃ p(x | x ) 采样。可以证明，由于变分界，t−1 t−1 t ，如果这一一步逆过程足够准确，则对 x ∼ p(x ) 进行采样并用 f 对 T 步骤 T 进行去噪，得到紧随 p(x ) 的 x。

<!-- EN -->
The denoiser f is a deep architecture that should model and allow sampling from f(x,x,t;w) ≃ p(x | x ). It can be shown, t−1 t−1 t thanks to a variational bound, that if this one-step reverse process is accurate enough, sampling x ∼ p(x ) and denoising T steps T with f results in x that follows p(x ).

<!-- ZH -->
0 训练 f 可以通过生成大量 (n) (n) 个序列 x,...,x，在每个序列中选取一个 t n 0 T，并最大化 X (n) (n) logf x,x,t;w 来实现。 n t −1 t n n 鉴于其扩散过程，Ho 等人。 [2020] 去噪的形式为：x | x ∼ 𝒩 (x +f(x,t;w);σ ), (7.1)

<!-- EN -->
0 Training f can be achieved by generating a large (n) (n) number of sequences x,...,x, picking a t n 0 T in each, and maximizing   X (n) (n) logf x,x,t;w. n t −1 t n n Given their diffusion process, Ho et al. [2020] have a denoising of the form: x | x ∼ 𝒩 (x +f(x,t;w);σ ), (7.1)

<!-- ZH -->
t−1 t 其中 σ 是解析定义的。在实践中，这样的模型最初纯粹是靠运气在随机噪声中产生结构幻觉，然后通过强化迄今为止获得的图像最有可能的延续，逐渐构建更多从噪声中出现的元素。

<!-- EN -->
t−1 t where σ is defined analytically. t In practice, such a model initially hallucinates structures by pure luck in the random noise, and then gradually builds more elements that emerge from the noise by reinforcing the most likely continuation of the image obtained thus far.

<!-- ZH -->
这种方法可以扩展到文本条件合成，以生成与描述匹配的图像。例如，尼科尔等人。 [2021] 在方程 7.1 的去噪分布平均值上添加一个偏差，该偏差朝着增加生成的图像和调节文本描述之间的 CLIP 匹配分数（参见第 6.6 节）的方向前进。

<!-- EN -->
This approach can bextended to textconditioned synthesis, to generate images that match a description. For instance, Nichol et al. [2021] add to the mean of the denoising distribution of Equation 7.1 a bias that goes in the direction of increasing the CLIP matching score (see § 6.6) between the produced image and the conditioning text description.
