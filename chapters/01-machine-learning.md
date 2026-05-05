# 1 机器学习 / 1 Machine Learning

<!-- ZH -->
第一章机器学习 深度学习在历史上属于更大的统计机器学习领域，因为它从根本上涉及能够从数据中学习表示的方法。所涉及的技术最初来自人工神经网络，“深度”限定词强调模型是长映射的组合，现在已知可以实现更高的性能。

<!-- EN -->
Chapter 1 Machine Learning Deep learning belongs historically to the larger field of statistical machine learning, as it fundamentally concerns methods that are able to learn representations from data. The techniques involved come originally from artificial neural networks, and the “deep” qualifier highlights that models are long compositions of mappings, now known to achieve greater performance.

<!-- ZH -->
深度模型的模块化、多功能性和可扩展性催生了大量特定的数学方法和软件开发工具，使深度学习成为一个独特而广阔的技术领域。

<!-- EN -->
The modularity, versatility, and scalability of deep models have resulted in a plethora of specific mathematical methods and software development tools, establishing deep learning as a distinct and vast technical field.

<!-- ZH -->
1.1 从数据中学习

<!-- EN -->
1.1 Learning from data

<!-- ZH -->
从数据训练的模型最简单的用例是当可以访问信号 x 时，例如车牌图片，人们想要从中预测数量，例如车牌上写的字符串。

<!-- EN -->
The simplest use case for a model trained from data is when a signal x is accessible, for instance, the picture of a license plate, from which one wants to predict a quantity, such as the string of characters written on the plate.

<!-- ZH -->
在许多现实世界中，x 是在不受控制的环境中捕获的高维信号，因此提出关联 x 和 y 的分析方法太复杂。 What one can do is to collect a large training set 𝒟 of pairs (x,y ), and devise a parametn ric model f.这是一段计算机代码，其中包含可调节其行为的可训练参数 w，因此，使用 * 适当的值 w，它是一个很好的预测器。这里的“好”意味着，如果将 x 赋予这段代码，则它计算的值 y^= f(x;w ) 是对 y 的良好估计，该值与训练集中的 x 相关联（如果它在那里）。

<!-- EN -->
In many real-world situations where x is a highdimensional signal captured in an uncontrolled environment, it is too complicated to come up with an analytical recipe that relates x and y. What one can do is to collect a large training set 𝒟 of pairs (x,y ), and devise a parametn ric model f. This is a piece of computer code that incorporates trainable parameters w that modulate its behavior, and such that, with the ∗ proper values w, it is a good predictor. “Good” here means that if an x is given to this piece ∗ of code, the value yˆ= f(x;w ) it computes is a good estimate of the y that would have been associated with x in the training set had it been there.

<!-- ZH -->
这种善良的概念通常用损失函数 ℒ(w) 来形式化，当 f(·;w) 在 𝒟 上很好时，损失函数就很小。然后，训练模型包括计算最小化 ℒ(w ) 的值 w。本书的大部分内容都是关于定义的，在现实场景中，它是预先定义的子模块的复杂组合。

<!-- EN -->
This notion of goodness is usually formalized with a loss ℒ(w) which is small when f(·;w) is good on 𝒟. Then, training the model consists ∗ of computing a value w that minimizes ℒ(w ). Most of the content of this book is about the definition of, which, in realistic scenarios, is a complex combination of pre-defined sub-modules.

<!-- ZH -->
组成 w 的可训练参数通常称为权重，类似于生物神经网络的突触权重。除了这些参数之外，模型通常还依赖于超参数，这些超参数是根据领域先验知识、最佳实践或资源限制设置的。它们也可以以某种方式进行优化，但使用的技术不同于用于优化 w 的技术。

<!-- EN -->
The trainable parameters that compose w are often called weights, by analogy with the synaptic weights of biological neural networks. In addition to these parameters, models usually depend on hyper-parameters, which are set according to domain prior knowledge, best practices, or resource constraints. They may also be optimized in some way, but with techniques different from those used to optimize w.

<!-- ZH -->
1.2 基函数回归

<!-- EN -->
1.2 Basis function regression

<!-- ZH -->
我们可以用一个简单的例子来说明模型的训练，其中 x 和 y 是两个实数，n 损失函数是均方误差： N X 1 2 ℒ(w) = (y −f(x;w)), (1.1) n N n=1 且 f(·;w) 是函数 f,...,f 的预定义基的线性组合，其中 w =

<!-- EN -->
We can illustrate the training of a model in a simple case where x and y are two real numbers, n the loss is the mean squared error: N X 1 2 ℒ(w) = (y −f(x;w)), (1.1) n N n=1 and f(·;w) is a linear combination of a predefined basis of functions f,...,f, with w =

<!-- ZH -->
1 K

<!-- EN -->
1 K

<!-- ZH -->
（w，...，w ）：

<!-- EN -->
(w,...,w ):

<!-- ZH -->
1 K

<!-- EN -->
1 K

<!-- ZH -->
K×f(x;w)=wf(x)。 k k=1 由于 f(x;w) 相对于 w s n k 是线性的，并且 ℒ(w) 相对于 f(x;w) 是二次的，n

<!-- EN -->
K X f(x;w) = w f (x). k k=1 Since f(x;w) is linear with respect to the w s n k and ℒ(w) is quadratic with respect to f(x;w), n

<!-- ZH -->
图 1.1：给定函数基础（蓝色曲线）

<!-- EN -->
Figure 1.1: Given a basis of functions (blue curves)

<!-- ZH -->
和训练集（黑点），我们可以计算前者的最佳线性组合（红色曲线）来近似后者的均方误差。损失函数 ℒ(w) 相对于 * w s 是二次方，并且找到最小化它的 w 可以将 k 归结为求解线性系统。请参阅图 1.1 以高斯核为 f 的示例。

<!-- EN -->
and a training set (black dots), we can compute an optimal linear combination of the former (red curve) to approximate the latter for the mean squared error. the loss ℒ(w) is quadratic with respect to the ∗ w s, and finding w that minimizes it boils down k to solving a linear system. See Figure 1.1 for an example with Gaussian kernels as f.

<!-- ZH -->
k

<!-- EN -->
k

<!-- ZH -->
1.3 欠拟合与过拟合

<!-- EN -->
1.3 Under and overfitting

<!-- ZH -->
一个关键因素是模型的能力（即模型的灵活性和适应不同数据的能力）与训练数据的数量和质量之间的相互作用。当容量不足时，模型无法拟合数据，导致训练时误差较高。这称为欠拟合。

<!-- EN -->
A key element is the interplay between the capacity of the model, that is its flexibility and ability to fit diverse data, and the amount and quality of the training data. When the capacity is insufficient, the model cannot fit the data, resulting in a high error during training. This is referred to as underfitting.

<!-- ZH -->
相反，当数据量不足时，如图1.2所示，模型通常会学习训练样例特有的特征，从而在训练过程中获得优异的性能，但代价是性能较差。

<!-- EN -->
On the contrary, when the amount of data is insufficient, as illustrated in Figure 1.2, the model will often learn characteristics specific to the training examples, resulting in excellent performance during training, at the cost of a worse

<!-- ZH -->
图1.2：如果训练数据量（黑点）

<!-- EN -->
Figure 1.2: If the amount of training data (black dots)

<!-- ZH -->
与模型的容量相比较小，训练期间拟合模型的经验性能（红色曲线）很差地反映了其与基础数据结构（细黑色曲线）的实际拟合，因此反映了其预测的有用性。

<!-- EN -->
is small compared to the capacity of the model, the empirical performance of the fitted model during training (red curve) reflects poorly its actual fit to the underlying data structure (thin black curve), and consequently its usefulness for prediction.

<!-- ZH -->
适合数据的全局结构，但新输入的性能较差。这种现象称为过度拟合。因此，应用机器学习艺术的很大一部分是设计不太灵活但仍然能够适应数据的模型。这是通过在模型中设计正确的归纳偏差来完成的，这意味着其结构对应于手头数据的基础结构。

<!-- EN -->
fit to the global structure of the data, and poor performance on new inputs. This phenomenon is referred to as overfitting. So, a large part of the art of applied machine learning is to design models that are not too flexible yet still able to fit the data. This is done by crafting the right inductive bias in a model, which means that its structure corresponds to the underlying structure of the data at hand.

<!-- ZH -->
尽管这种经典观点与合理大小的深度模型相关，但对于具有大量可训练参数和极限容量但在预测方面仍然表现良好的大型模型来说，事情会变得混乱。我们将在第 3.6 节和第 3.7 节中再次讨论这一点。

<!-- EN -->
Even though this classical perspective is relevant for reasonably-sized deep models, things get confusing with large ones that have a very large number of trainable parameters and extreme capacity yet still perform well on prediction. We will come back to this in § 3.6 and § 3.7.

<!-- ZH -->
1.4 模型类别

<!-- EN -->
1.4 Categories of models

<!-- ZH -->
我们可以将机器学习模型的使用分为三大类： • 回归包括在给定输入信号 X 的情况下预测 K 个连续值向量 y ∈ R，例如，对象的几何位置。这是我们在第 1.2 节中看到的设置的多维概括。训练集由输入信号和真实值对组成。

<!-- EN -->
We can organize the use of machine learning models into three broad categories: • Regression consists of predicting a K continuous-valued vector y ∈ R, for instance, a geometrical position of an object, given an input signal X. This is a multi-dimensional generalization of the setup we saw in § 1.2. The training set is composed of pairs of an input signal and a ground-truth value.

<!-- ZH -->
• 分类旨在预测有限集{1,...,C} 中的值，例如图像X 的标签Y。与回归一样，训练集由成对的输入信号和真实量（这里是来自该集的标签）组成。解决这个问题的标准方法是预测每个潜在类别的分数，以便正确的类别具有最高分数。

<!-- EN -->
• Classification aims at predicting a value from a finite set {1,...,C}, for instance, the label Y of an image X. As with regression, the training set is composed of pairs of input signal, and groundtruth quantity, here a label from that set. The standard way of tackling this is to predict one score per potential class, such that the correct class has the maximum score.

<!-- ZH -->
• 密度建模的目标是对数据μ X 本身（例如图像）的概率密度函数进行建模。在这种情况下，训练集由值 x 组成，没有要预测的关联量，并且训练模型应允许评估概率密度函数，或从分布中采样，或两者兼而有之。

<!-- EN -->
• Density modeling has as its objective to model the probability density function of the data μ X itself, for instance, images. In that case, the training set is composed of values x without associn ated quantities to predict, and the trained model should allow for the evaluation of the probability density function, or sampling from the distribution, or both.

<!-- ZH -->
回归和分类通常都被称为监督学习，因为在训练期间需要作为目标的要预测的值必须由例如人类专家提供。相反，密度建模通常被视为无监督学习，因为它足以获取现有数据而无需生成相关的基本事实。

<!-- EN -->
Both regression and classification are generally referred to as supervised learning, since the value to be predicted, which is required as a target during training, has to be provided, for instance, by human experts. On the contrary, density modeling is usually seen as unsupervised learning, since it is sufficient to take existing data without the need for producing an associated ground-truth.

<!-- ZH -->
这三个类别并不是互不相干的；例如，分类可以被转换为类别分数回归，或者离散序列密度建模为迭代分类。此外，它们并不涵盖所有情况。人们可能想要预测复合量或多类，或者对信号条件下的密度进行建模。

<!-- EN -->
These three categories are not disjoint; for instance, classification can be cast as class-score regression, or discrete sequence density modeling as iterated classification. Furthermore, they do not cover all cases. One may want to predict compounded quantities, or multiple classes, or model a density conditional on a signal.
