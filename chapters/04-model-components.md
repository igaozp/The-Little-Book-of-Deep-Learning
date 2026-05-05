# 4 模型组件 / 4 Model Components

<!-- ZH -->
第 4 章模型组件 深度模型只不过是复杂的张量计算，最终可以从线性代数和分析分解为标准数学运算。多年来，该领域开发了大量语义清晰的高级模块以及组合这些模块的复杂模型，这些模型已被证明在特定应用领域是有效的。

<!-- EN -->
Chapter 4 Model Components A deep model is nothing more than a complex tensorial computation that can ultimately be decomposed into standard mathematical operations from linear algebra and analysis. Over the years, the field has developed a large collection of high-level modules with a clear semantic, and complex models combining these modules, which have proven to be effective in specific application domains.

<!-- ZH -->
经验证据和理论结果表明，更深的架构（即长的映射组合）可以实现更好的性能。正如我们在第 3.4 节中看到的，由于梯度消失，训练这样的模型具有挑战性，并且多项重要的技术贡献缓解了这个问题。

<!-- EN -->
Empirical evidence and theoretical results show that greater performance is achieved with deeper architectures, that is, long compositions of mappings. As we saw in section § 3.4, training such a model is challenging due to the vanishing gradient, and multiple important technical contributions have mitigated this issue.

<!-- ZH -->
4.1 层的概念

<!-- EN -->
4.1 The notion of layer

<!-- ZH -->
我们将层称为标准复杂复合张量运算，这些运算经过设计并根据经验确定为通用且高效。它们通常包含可训练的参数，并对应于设计和描述大型深度模型的方便的粒度级别。该术语继承自简单的多层神经网络，尽管现代模型可能采用此类模块的复杂图的形式，并结合多个并行路径。

<!-- EN -->
We call layers standard complex compounded tensor operations that have been designed and empirically identified as being generic and efficient. They often incorporate trainable parameters and correspond to a convenient level of granularity for designing and describing large deep models. The term is inherited from simple multi-layer neural networks, even though modern models may take the form of a complex graph of such modules, incorporating multiple parallel pathways.

<!-- ZH -->
Y 4×4 g n=4 f ×K 32×32 X 在接下来的几页中，我尝试遵循上面所示的模型描述约定： • 运算符/层被描述为方框， • 较深的颜色表示它们嵌入了可训练参数， • 非默认值超参数在其右侧以蓝色添加， • 带有乘法因子的虚线外框表示一组层被串联复制，每个层都有自己的一组可训练参数，如果任何，以及 • 在某些情况下，当输出的维度与输入不同时，在右侧指定。

<!-- EN -->
Y 4×4 g n=4 f ×K 32×32 X In the following pages, I try to stick to the convention for model depiction illustrated above: • operators / layers are depicted as boxes, • darker coloring indicates that they embed trainable parameters, • non-default valued hyper-parameters are added in blue on their right, • a dashed outer frame with a multiplicative factor indicates that a group of layers is replicated in series, each with its own set of trainable parameters, if any, and • in some cases, the dimension of their output is specified on the right when it differs from their input.

<!-- ZH -->
此外，具有复杂内部结构的层被描绘为具有更大的高度。

<!-- EN -->
Additionally, layers that have a complex internal structure are depicted with a greater height.

<!-- ZH -->
4.2 线性层

<!-- EN -->
4.2 Linear layers

<!-- ZH -->
就计算和参数数量而言，最重要的模块是线性层。他们受益于数十年在矩阵运算算法和芯片设计方面的研究和工程。请注意，深度学习中的术语“线性”通常不恰当地指代仿射运算，它是线性表达式和常数偏差的总和。

<!-- EN -->
The most important modules in terms of computation and number of parameters are the Linear layers. They benefit from decades of research and engineering in algorithmic and chip design for matrix operations. Note that the term “linear” in deep learning generally refers improperly to an affine operation, which is the sum of a linear expression and a constant bias.

<!-- ZH -->
全连接层 最基本的线性层是全连接层，由大小为 D ×D 的可训练权重矩阵 W 和维度为 D 的偏置向量 b 参数化。它实现了泛化到任意张量形状的仿射变换，其中补充维度被解释为向量索引。形式上，给定维度为 D × ··· ×D ×D 的输入 X，它计算

<!-- EN -->
Fully connected layers The most basic linear layer is the fully connected layer, parameterized by a trainable weight ma- ′ trixW of size D ×D and bias vector b of dimen- ′ sion D. It implements an affine transformation generalized to arbitrary tensor shapes, where the supplementary dimensions are interpreted as vector indexes. Formally, given an input X of dimension D × ··· ×D ×D, it computes an

<!-- ZH -->
1 K

<!-- EN -->
1 K

<!-- ZH -->
′ 输出维度为 D × ··· ×D ×D 的 Y

<!-- EN -->
′ output Y of dimension D × ··· ×D ×D with

<!-- ZH -->
1 K

<!-- EN -->
1 K

<!-- ZH -->
∀d,...,d,

<!-- EN -->
∀d,...,d,

<!-- ZH -->
1 K

<!-- EN -->
1 K

<!-- ZH -->
Y [d,...,d ] = W X[d,...,d ] +b.

<!-- EN -->
Y [d,...,d ] = W X[d,...,d ] +b.

<!-- ZH -->
1 K 1 K

<!-- EN -->
1 K 1 K

<!-- ZH -->
虽然乍一看，这种仿射运算似乎仅限于旋转、对称和平移等几何变换，但实际上它可以做更多的事情。特别是，用于降维或信号过滤的投影，而且从点积作为相似性度量的角度来看，矩阵向量积可以解释为计算由输入向量编码的查询与由矩阵行编码的键之间的匹配分数。

<!-- EN -->
While at first sight such an affine operation seems limited to geometric transformations such as rotations, symmetries, and translations, it can in fact do more than that. In particular, projections for dimension reduction or signal filtering, but also, from the perspective of the dot product being a measure of similarity, a matrix-vector product can be interpreted as computing matching scores between the queries, as encoded by the input vectors, and keys, as encoded by the matrix rows.

<!-- ZH -->
正如我们在第 3.3 节中看到的，梯度下降从参数的随机初始化开始。如果这样做太天真，如第 3.4 节所示，网络可能会遭受激活和梯度爆炸或消失的影响 [Glorot 和 Bengio，2010]。深度学习框架实现初始化方法，特别是根据输入的维度缩放随机参数，以保持激活的方差恒定并防止病态行为。

<!-- EN -->
As we saw in § 3.3, the gradient descent starts with the parameters’ random initialization. If this is done too naively, as seen in § 3.4, the network may suffer from exploding or vanishing activations and gradients [Glorot and Bengio, 2010]. Deep learning frameworks implement initialization methods that in particular scale the random parameters according to the dimension of the input to keep the variance of the activations constant and prevent pathological behaviors.

<!-- ZH -->
卷积层线性层可以通过将任意形状的张量重塑为向量来将其作为输入，只要它具有正确数量的系数即可。然而，这样的层不太适合处理- Y ψ ψ X Y ψ ψ X...

<!-- EN -->
Convolutional layers A linear layer can take as input an arbitrarilyshaped tensor by reshaping it into a vector, as long as it has the correct number of coefficients. However, such a layer is poorly adapted to deal- Y ϕ ψ X Y ϕ ψ X...

<!-- ZH -->
Y ϕ ψ X 1D transposed 1D convolution convolution

<!-- EN -->
Y ϕ ψ X 1D transposed 1D convolution convolution

<!-- ZH -->
图 4.1：一维卷积（左）作为输入

<!-- EN -->
Figure 4.1: A 1D convolution (left) takes as input

<!-- ZH -->
D×T 张量 X，将相同的仿射映射 ψ(·;w) 应用于形状 D×K 的每个子张量，并将结果 D ×1 张量存储到 Y 中。一维转置卷积（右）将 D×T 张量作为输入，将相同的仿射映射 ψ(·;w) 应用于形状 D×1 的每个子张量，并对移位后的结果 ′ D ×K 张量求和。两者都可以处理不同大小的输入。

<!-- EN -->
a D×T tensor X, applies the same affine mapping ϕ(·;w) to every sub-tensor of shape D×K, and stores ′ the resulting D ×1 tensors into Y. A 1D transposed convolution (right) takes as input a D×T tensor, applies the same affine mapping ψ(·;w) to every subtensor of shape D×1, and sums the shifted resulting ′ D ×K tensors. Both can process inputs of different sizes.

<!-- ZH -->
D W H ϕ ψ Y X X Y 2D transposed 2D convolution convolution

<!-- EN -->
D W H ϕ ψ Y X X Y 2D transposed 2D convolution convolution

<!-- ZH -->
图 4.2：2D 卷积（左）将 a 作为输入

<!-- EN -->
Figure 4.2: A 2D convolution (left) takes as input a

<!-- ZH -->
D×H×W 张量X，将相同的仿射映射 ψ(·;w) 应用于形状为 D×K×L 的每个子张量，并且 ′ 将所得的 D ×1×1 张量存储到 Y 中。2D 转置卷积（右）将 D× H×W 张量作为输入，应用相同的仿射映射 ψ(·;w)

<!-- EN -->
D×H×W tensorX, applies the same affine mapping ϕ(·;w) to every sub-tensor of shape D×K×L, and ′ stores the resulting D ×1×1 tensors into Y. A 2D transposed convolution (right) takes as input a D× H×W tensor, applies the same affine mappingψ(·;w)

<!-- ZH -->
到每个 D×1×1 子张量，并将移位后的 D ×K×L 张量求和为大张量的 Y。因为参数的数量和操作的数量与输入和输出维度的乘积成正比。例如，要处理大小为 256×256 的 RGB 图像作为输入并计算相同大小的结果，需要大约 10 个 4×10 参数和乘法。

<!-- EN -->
to every D×1×1 sub-tensor, and sums the shifted ′ resulting D ×K×L tensors into Y. ing with large tensors, since the number of parameters and number of operations are proportional to the product of the input and output dimensions. For instance, to process an RGB image of size 256×256 as input and compute a result of the same size, it would require approxi- 10 mately 4×10 parameters and multiplications.

<!-- ZH -->
除了这些实际问题之外，大多数高维信号都是强结构化的。对于 Y Φ Y X Φ p= 2 X 填充 Y Y Φ Φ X X s= 2... d= 2 步幅扩张

<!-- EN -->
Besides these practical issues, most of the highdimension signals are strongly structured. For Y ϕ Y X ϕ p= 2 X Padding Y Y ϕ ϕ X X s= 2... d= 2 Stride Dilation

<!-- ZH -->
图 4.3：除了内核大小和输入数量

<!-- EN -->
Figure 4.3: Beside its kernel size and number of input

<!-- ZH -->
/ 输出通道，卷积接受三个超参数：步长 s（左）调节通过输入张量时的步长，填充 p（右上）指定在处理输入张量之前在输入张量周围添加多少个零条目，膨胀 d（右下）参数化滤波器系数之间的索引计数。

<!-- EN -->
/ output channels, a convolution admits three hyperparameters: the stride s (left) modulates the step size when going through the input tensor, the padding p (top right) specifies how many zero entries are added around the input tensor before processing it, and the dilation d (bottom right) parameterizes the index count between coefficients of the filter.

<!-- ZH -->
例如，图像在平移、缩放和某些对称性方面表现出短期相关性和统计平稳性。这并没有反映在全连接层的感应偏置中，它完全忽略了信号结构。

<!-- EN -->
instance, images exhibit short-term correlations and statistical stationarity with respect to translation, scaling, and certain symmetries. This is not reflected in the inductive bias of a fully connected layer, which completely ignores the signal structure.

<!-- ZH -->
为了利用这些规律，选择的工具是卷积层，它也是仿射的，但在本地处理时间序列或二维信号，到处都使用相同的算子。一维卷积主要由三个超参数定义：内核大小 K、输入通道数 D、输出通道数 D，以及 ′ D×K D ×1 仿射映射 phi(·;w): R → R 的可训练参数 w。

<!-- EN -->
To leverage these regularities, the tool of choice is convolutional layers, which are also affine, but process time-series or 2D signals locally, with the same operator everywhere. A 1D convolution is mainly defined by three hyper-parameters: its kernel size K, its number of input channels D, its number of output chan- ′ nels D, and by the trainable parameters w of an ′ D×K D ×1 affine mapping ϕ(·;w): R → R.

<!-- ZH -->
它可以处理任何大小为 D×T 且 T ≥ K 的张量 X，并将 phi(·;w) 应用于 X 的每个大小为 D×K 的子张量，将结果存储在大小为 D ×(T −K+ 1) 的张量 ′ Y 中，如图所示

<!-- EN -->
It can process any tensor X of size D×T with T ≥ K, and applies ϕ(·;w) to every sub-tensor of sizeD×K ofX, storing the results in a tensor ′ Y of size D ×(T −K+ 1), as pictured in Figure

<!-- ZH -->
4.1 (left).

<!-- EN -->
4.1 (left).

<!-- ZH -->
2D 卷积与之类似，但具有 K×L 内核，并采用 D×H ×W 张量作为输入（参见图 4.2，左）。两个算子都具有可训练参数 ′ 那些 phi 的参数，可以分别设想为大小为 D×K 或 D×K×L 的 D 个滤波器，以及维度为 D 的偏置向量 ′。

<!-- EN -->
A 2D convolution is similar but has a K×L kernel and takes as input a D×H ×W tensor (see Figure 4.2, left). Both operators have for trainable parameters ′ those of ϕ that can be envisioned as D filters of size D×K or D×K×L respectively, and a ′ bias vector of dimension D.

<!-- ZH -->
这样的层与平移是等变的，这意味着如果输入信号被平移，那么输出也会被类似地变换。当处理其分布对于平移不变的信号时，此属性会产生理想的归纳偏差。

<!-- EN -->
Such a layer is equivariant to translation, meaning that if the input signal is translated, the output is similarly transformed. This property results in a desirable inductive bias when dealing with a signal whose distribution is invariant to translation.

<!-- ZH -->
它们还允许三个额外的超参数，如图 4.3 所示： • 填充指定在处理输入张量之前应在输入张量周围添加多少个零系数，特别是在内核大小大于 1 时维持张量大小。其默认值为 0。

<!-- EN -->
They also admit three additional hyper-parameters, illustrated on Figure 4.3: • The padding specifies how many zero coefficients should be added around the input tensor before processing it, particularly to maintain the tensor size when the kernel size is greater than one. Its default value is 0.

<!-- ZH -->
• 步幅指定在处理输入时使用的步长，允许使用大步长以几何方式减小输出大小。其默认值为1。 • 膨胀指定局部仿射算子的滤波器系数之间的索引计数。它的默认值为 1，更大的值对应于在系数之间插入零，这会增加滤波器/内核大小，同时保持可训练参数的数量 - W H 模型深度

<!-- EN -->
• The stride specifies the step size used when going through the input, allowing one to reduce the output size geometrically by using large steps. Its default value is 1. • The dilation specifies the index count between the filter coefficients of the local affine operator. Its default value is 1, and greater values correspond to inserting zeros between the coefficients, which increases the filter / kernel size while keeping the number of trainable parame- W H Model depth

<!-- ZH -->
图 4.4：给定一系列卷积中的激活

<!-- EN -->
Figure 4.4: Given an activation in a series of convolu-

<!-- ZH -->
化层（此处为红色），其感受野是输入信号（蓝色）中调制其值的区域。每个中间卷积层都会将该区域的宽度和高度增加到内核的宽度和高度。

<!-- EN -->
tion layers, here in red, its receptive field is the area in the input signal, in blue, that modulates its value. Each intermediate convolutional layer increases the width and height of that area by roughly those of the kernel.

<!-- ZH -->
条款不变。除了通道数之外，卷积的输出通常小于其输入。在没有填充或膨胀的一维情况下，如果输入的大小为 T，内核的大小为 K，步幅为 S，则输出的大小为 ′ T = (T −K)/S+ 1。

<!-- EN -->
ters unchanged. Except for the number of channels, a convolution’s output is usually smaller than its input. In the 1D case without padding nor dilation, if the input is of size T, the kernel of size K, and the stride is S, the output is of size ′ T = (T −K)/S+ 1.

<!-- ZH -->
给定由卷积层计算的激活，或某个位置处所有通道的值向量，它所依赖的输入信号部分称为其感受野（见图 4.4）。对应于 D×H×W 激活张量的单个通道的 H×W 子张量之一称为激活图。

<!-- EN -->
Given an activation computed by a convolutional layer, or the vector of values for all the channels at a certain location, the portion of the input signal that it depends on is called its receptive field (see Figure 4.4). One of the H ×W subtensors corresponding to a single channel of a D×H ×W activation tensor is called an activation map.

<!-- ZH -->
卷积用于重新组合信息，通常是为了减少表示的空间大小，以换取更多数量的通道，从而转化为更丰富的局部表示。它们可以实现微分运算符，例如边缘检测器或模板匹配机制。一系列这样的层也可以被设想为组合和分层表示[Zeiler and Fergus, 2014]，或者作为扩散过程，其中信息在通过层时可以通过内核大小的一半进行传输。

<!-- EN -->
Convolutions are used to recombine information, generally to reduce the spatial size of the representation, in exchange for a greater number of channels, which translates into a richer local representation. They can implement differential operators such as edge-detectors, or template matching mechanisms. A succession of such layers can also be envisioned as a compositional and hierarchical representation [Zeiler and Fergus, 2014], or as a diffusion process in which information can be transported by half the kernel size when passing through a layer.

<!-- ZH -->
逆运算是转置卷积，它也由局部仿射算子组成，由与卷积类似的超参数和可训练参数定义，但例如，在一维情况下，将仿射映射 - ′ D×1 D ×K ping ψ(·;w): R → R 应用于输入的每个 D×1 子张量，并对移位的 ′ D ×K 结果张量求和以计算其输出。

<!-- EN -->
A converse operation is the transposed convolution that also consists of a localized affine operator, defined by similar hyper and trainable parameters as the convolution, but which, for instance, in the 1D case, applies an affine map- ′ D×1 D ×K ping ψ(·;w): R → R, to every D×1 sub-tensor of the input, and sums the shifted ′ D ×K resulting tensors to compute its output.

<!-- ZH -->
这样的算子增加了信号的大小，可以直观地理解为一个合成过程（见图 4.1，右，图 4.2，右）。一系列卷积层是将大维信号（例如图像或声音样本）映射到低维张量的常用架构。例如，这可以用于获取分类或压缩表示的类别分数。转置卷积层以相反的方式从压缩表示构建大维信号，以评估压缩表示是否包含足够的信息来重建信号或用于合成，因为相比低维表示更容易学习密度模型。我们将在第 5.2 节中重新讨论这一点。

<!-- EN -->
Such an operator increases the size of the signal and can be understood intuitively as a synthesis process (see Figure 4.1, right, and Figure 4.2, right). A series of convolutional layers is the usual architecture for mapping a large-dimension signal, such as an image or a sound sample, to a lowdimension tensor. This can be used, for instance, to get class scores for classification or a compressed representation. Transposed convolution layers are used the opposite way to build a largedimension signal from a compressed representation, either to assess that the compressed representation contains enough information to reconstruct the signal or for synthesis, as it is easier to learn a density model over a low-dimension representation. We will revisit this in § 5.2.

<!-- ZH -->
4.3 激活函数

<!-- EN -->
4.3 Activation functions

<!-- ZH -->
如果网络仅组合线性组件，那么它本身就是线性算子，因此必须具有非线性运算。这些特别是通过激活函数来实现的，激活函数是通过映射单独变换输入张量的每个分量的层，从而产生相同形状的张量。

<!-- EN -->
If a network were combining only linear components, it would itself be a linear operator, so it is essential to have non-linear operations. These are implemented in particular with activation functions, which are layers that transform each component of the input tensor individually through a mapping, resulting in a tensor of the same shape.

<!-- ZH -->
有许多不同的激活函数，但最常用的是整流线性单元 (ReLU) [Glorot et al., 2011]，它将负值设置为零并保持正值不变（参见图 4.5，右上角）： ( 如果 x < 0，则为 0，否则 relu(x) = x。

<!-- EN -->
There are many different activation functions, but the most used is the Rectified Linear Unit (ReLU) [Glorot et al., 2011], which sets negative values to zero and keeps positive values unchanged (see Figure 4.5, top right): ( 0 if x < 0, relu(x) = x otherwise.

<!-- ZH -->
鉴于深度学习的核心训练策略依赖于梯度，拥有一个在零处不可微且在实线一半上恒定的映射似乎是有问题的。然而，梯度下降所需的主要属性是梯度平均具有信息性。参数初始化和数据标准化使一半的激活为正值 Tanh ReLU Leaky ReLU GELU

<!-- EN -->
Given that the core training strategy of deeplearning relies on the gradient, it may seem problematic to have a mapping that is not differentiable at zero and constant on half the real line. However, the main property gradient descent requires is that the gradient is informative on average. Parameter initialization and data normalization make half of the activations positive Tanh ReLU Leaky ReLU GELU

<!-- ZH -->
图 4.5：激活函数。

<!-- EN -->
Figure 4.5: Activation functions.

<!-- ZH -->
当培训开始时，确保情况确实如此。在 ReLU 推广之前，标准激活函数是双曲正切（Tanh，见图 4.5，左上），它在负值和正值两侧都以指数方式快速饱和，加剧了梯度消失。

<!-- EN -->
when the training starts, ensuring that this is the case. Before the generalization of ReLU, the standard activation function was the hyperbolic tangent (Tanh, see Figure 4.5, top left) which saturates exponentially fast on both the negative and positive sides, aggravating the vanishing gradient.

<!-- ZH -->
其他流行的激活函数遵循相同的想法，即保持正值不变并压缩负值。泄漏ReLU

<!-- EN -->
Other popular activation functions follow the same idea of keeping positive values unchanged and squashing the negative values. Leaky ReLU

<!-- ZH -->
[Maas et al., 2013] applies a small positive multi-

<!-- EN -->
[Maas et al., 2013] applies a small positive multi-

<!-- ZH -->
将因子叠加到负值（见图 4.5，左下）：（ ax if x < 0，leakyrelu(x) = x，否则。GELU [Hendrycks and Gimpel, 2016] 是使用高斯分布的累积分布函数定义的，即：gelu(x) = xP(Z ≤ x)，其中 Z ∼ 𝒩 (0,1)。它的行为大致类似于平滑 ReLU （见图 4.5，右下）。

<!-- EN -->
plying factor to the negative values (see Figure 4.5, bottom left): ( ax if x < 0, leakyrelu(x) = x otherwise. And GELU [Hendrycks and Gimpel, 2016] is defined using the cumulative distribution function of the Gaussian distribution, that is: gelu(x) = xP(Z ≤ x), where Z ∼ 𝒩 (0,1). It roughly behaves like a smooth ReLU (see Figure 4.5, bottom right).

<!-- ZH -->
激活函数的选择，特别是 ReLU 变体中的选择，通常是由经验性能驱动的。

<!-- EN -->
The choice of an activation function, in particular among the variants of ReLU, is generally driven by empirical performance.

<!-- ZH -->
4.4 池化

<!-- EN -->
4.4 Pooling

<!-- ZH -->
减少信号大小的一种经典策略是使用池化操作，将多个激活组合成一个理想地总结信息的激活。此类最标准的操作是最大池化层，它与卷积类似，可以在一维和二维中操作，并由内核大小定义。

<!-- EN -->
A classical strategy to reduce the signal size is to use a pooling operation that combines multiple activations into one that ideally summarizes the information. The most standard operation of this class is the max pooling layer, which, similarly to convolution, can operate in 1D and 2D and is defined by a kernel size.

<!-- ZH -->
在其标准形式中，该层在空间大小等于内核大小的非重叠子张量上计算每个通道的最大激活。这些值存储在与输入具有相同通道数的结果张量中，并且其空间大小除以内核大小。与卷积一样，该运算符具有三个超参数：填充、步幅和膨胀，默认情况下步幅等于内核大小。较小的步幅会产生较大的结果张量，遵循与卷积相同的公式（参见第 4.2 节）。

<!-- EN -->
In its standard form, this layer computes the maximum activation per channel, over nonoverlapping sub-tensors of spatial size equal to the kernel size. These values are stored in a result tensor with the same number of channels as the input, and whose spatial size is divided by the kernel size. As with the convolution, this operator has three hyper-parameters: padding, stride, and dilation, with the stride being equal to the kernel size by default. A smaller stride results in a larger resulting tensor, following the same formula as for convolutions (see § 4.2).

<!-- ZH -->
最大运算可以直观地解释为逻辑或，或者，当它遵循一系列计算零件存在的局部分数的卷积层时，作为对零件的至少一个实例存在的编码方式。它失去了精确的位置，使其 Y max X Y max X...

<!-- EN -->
The max operation can be intuitively interpreted as a logical disjunction, or, when it follows a series of convolutional layers that compute local scores for the presence of parts, as a way of encoding that at least one instance of a part is present. It loses precise location, making it Y max X Y max X...

<!-- ZH -->
Y max X 1D max pooling

<!-- EN -->
Y max X 1D max pooling

<!-- ZH -->
图 4.6：一维最大池化将 D×T 作为输入

<!-- EN -->
Figure 4.6: A 1D max pooling takes as input a D×T

<!-- ZH -->
张量 X，计算非重叠 1× L 子张量（蓝色）的最大值，并将结果值（红色）存储在 D×(T /L) 张量 Y 中。对局部变形不变。标准替代方案是平均池层，它计算子张量的平均值而不是最大值。这是一个线性操作，而最大池化则不是。

<!-- EN -->
tensor X, computes the max over non-overlapping 1× L sub-tensors (in blue) and stores the resulting values (in red) in a D×(T /L) tensor Y. invariant to local deformations. A standard alternative is the average pooling layer that computes the average instead of the maximum over the sub-tensors. This is a linear operation, whereas max pooling is not.

<!-- ZH -->
4.5 Dropout

<!-- EN -->
4.5 Dropout

<!-- ZH -->
某些层的设计目的是明确促进训练或改进学习的表示。此类的主要贡献之一是 dropout [Srivastava et al., 2014]。这样的层没有可训练的参数，但有一个超参数 p，并采用任意形状的张量作为输入。

<!-- EN -->
Some layers have been designed to explicitly facilitate training or improve the learned representations. One of the main contributions of that sort was dropout [Srivastava et al., 2014]. Such a layer has no trainable parameters, but one hyperparameter, p, and takes as input a tensor of arbitrary shape.

<!-- ZH -->
它通常在测试期间关闭，在这种情况下其输出等于其输入。当它处于活动状态时，它有概率 p 将输入张量的每次激活独立设置为零，并且 1 会将所有激活重新缩放 1−p 倍以保持期望值不变（见图 4.7）。

<!-- EN -->
It is usually switched off during testing, in which case its output is equal to its input. When it is active, it has a probability p of setting to zero each activation of the input tensor independently, and 1 it re-scales all the activations by a factor of 1−p to maintain the expected value unchanged (see Figure 4.7).

<!-- ZH -->
退出背后的动机是支持有意义的个人激活并阻止群体代表性。由于一组 k 个激活通过 k 个 dropout 层保持完整的概率为 (1−p)，因此联合表示变得不可靠，从而使训练过程避免使用它们。它也可以被视为一种噪声注入，使训练更加稳健。

<!-- EN -->
The motivation behind dropout is to favor meaningful individual activation and discourage group representation. Since the probability that a group of k activations remains intact through k a dropout layer is (1−p), joint representations become unreliable, making the training procedure avoid them. It can also be seen as a noise injection that makes the training more robust.

<!-- ZH -->
处理图像和 2D 张量时， Y 10 10 10 10 10 1 1 10 10 1 × × 1−p 10 10 1 10 10 1 X 训练测试

<!-- EN -->
When dealing with images and 2D tensors, the Y 10 10 10 10 10 1 1 10 10 1 × × 1−p 10 10 1 10 10 1 X Train Test

<!-- ZH -->
图 4.7：Dropout 可以处理任意张量

<!-- EN -->
Figure 4.7: Dropout can process a tensor of arbitrary

<!-- ZH -->
形状。在训练期间（左），它以概率 p 将激活值随机设置为零，并应用乘法因子来保持预期值不变。在测试期间（右），它保持所有激活不变。

<!-- EN -->
shape. During training (left), it sets activations at random to zero with probability p and applies a multiplying factor to keep the expected values unchanged. During test (right), it keeps all the activations unchanged.

<!-- ZH -->
信号的短期相关性和由此产生的冗余抵消了丢失的影响，因为可以从其邻居推断出设置为零的激活。因此，2D 张量的 dropout 将整个通道设置为零，而不是单独的激活（见图 4.8）。

<!-- EN -->
short-term correlation of the signals and the resulting redundancy negate the effect of dropout, since activations set to zero can be inferred from their neighbors. Hence, dropout for 2D tensors sets entire channels to zero instead of individual activations (see Figure 4.8).

<!-- ZH -->
尽管 dropout 通常用于改进训练并且在推理过程中处于非活动状态，但它可以在某些设置中用作随机化策略，例如，根据经验估计置信度分数 [Gal 和 Ghahramani，2015]。

<!-- EN -->
Although dropout is generally used to improve training and is inactive during inference, it can be used in certain setups as a randomization strategy, for instance, to estimate empirically confidence scores [Gal and Ghahramani, 2015].

<!-- ZH -->
D H,W B 1 × 1 0 1 0 1 × 1−p Train Test

<!-- EN -->
D H,W B 1 × 1 0 1 0 1 × 1−p Train Test

<!-- ZH -->
图 4.8：图像等 2D 信号通常表现出

<!-- EN -->
Figure 4.8: 2D signals such as images generally exhibit

<!-- ZH -->
强烈的短期相关性和个体激活可以从邻居中推断出来。这种冗余消除了标准非结构化 dropout 的影响，因此 2D 张量的常用 dropout 层会丢弃整个通道而不是单个值。

<!-- EN -->
strong short-term correlation and individual activations can be inferred from their neighbors. This redundancy nullifies the effect of the standard unstructured dropout, so the usual dropout layer for 2D tensors drops entire channels instead of individual values.

<!-- ZH -->
4.6 归一化层

<!-- EN -->
4.6 Normalizing layers

<!-- ZH -->
促进深度架构训练的一类重要算子是归一化层，它强制激活组的经验均值和方差。该系列中的主要层是批量归一化 [Ioffe and Szegedy, 2015]，这是处理批量而不是单个样本的唯一标准层。它由超参数 D 和两个系列可训练标量参数 β,...,β 和 γ,...,γ 参数化。

<!-- EN -->
An important class of operators to facilitate the training of deep architectures are the normalizing layers, which force the empirical mean and variance of groups of activations. The main layer in that family is batch normalization [Ioffe and Szegedy, 2015], which is the only standard layer to process batches instead of individual samples. It is parameterized by a hyper-parameter D and two series of trainable scalar parameters β,...,β and γ,...,γ.

<!-- ZH -->
1 D 1 D

<!-- EN -->
1 D 1 D

<!-- ZH -->
给定一批 B 样本 x,...,x，尺寸为

<!-- EN -->
Given a batch of B samples x,...,x of dimen-

<!-- ZH -->
1 B

<!-- EN -->
1 B

<!-- ZH -->
sion D 时，它首先计算整个批次中每个 D 分量的经验平均值 mˆ 和方差 vˆ d： B X 1 mˆ = x d b,d B b=1 B X 1 2 vˆ = (x −mˆ ), d b,d B b=1，从中计算每个分量 x 的归一化值 z，经验 b,d 均值 0 和方差 1，并从中得出最终结果值 y 和均值β 和标准 deb,d D H,W B γ ·+β γ ·+β d,h,w √ (· −mˆ )/ vˆ +ϵ (· −mˆ )/ vˆ +ϵ d b 批量归一化层归一化

<!-- EN -->
sion D, it first computes for each of the D components an empirical mean mˆ and variance vˆ d across the batch: B X 1 mˆ = x d b,d B b=1 B X 1 2 vˆ = (x −mˆ ), d b,d B b=1 from which it computes for every component x a normalized value z, with empirical b,d mean 0 and variance 1, and from it the final result value y with mean β and standard deb,d D H,W B γ ·+β γ ·+β d,h,w √ (· −mˆ )/ vˆ +ϵ (· −mˆ )/ vˆ +ϵ d b batchnorm layernorm

<!-- ZH -->
图 4.9：批量归一化（左）归一化为

<!-- EN -->
Figure 4.9: Batch normalization (left) normalizes in

<!-- ZH -->
给定 d 的每组激活的均值和方差，并使用每个 d 的学习参数缩放/移动同一组激活。层归一化（右）对某个 b 的每组激活进行归一化，并针对给定的 d、h 缩放/移动每组激活，并使用由相同索引的学习参数。

<!-- EN -->
mean and variance each group of activations for a given d, and scales/shifts that same group of activation with learned parameters for each d. Layer normalization (right) normalizes each group of activations for a certain b, and scales/shifts each group of activations for a given d,h,with learned parameters indexed by the same.

<!-- ZH -->
路径 γ： d x −mˆ b,d √ ∀b, z = b,d vˆ +ϵ d y = γ z +β。 b,d 由于此标准化是跨批次定义的，因此仅在训练期间完成。在测试过程中，该层根据整个训练集上的 d 移动平均值估计的 mˆ s 和 vˆ s 来转换各个样本，这可以归结为每个组件的固定仿射变换。

<!-- EN -->
viation γ: d x −mˆ b,d √ ∀b, z = b,d vˆ +ϵ d y = γ z +β. b,d Because this normalization is defined across a batch, it is done only during training. During testing, the layer transforms individual samples according to the mˆ s and vˆ s estimated with a d moving average over the full training set, which boils down to a fixed affine transformation per component.

<!-- ZH -->
批量归一化背后的动机是避免训练期间网络早期层的缩放变化影响后续的所有层，然后这些层必须相应地调整其可训练参数。尽管实际的行动模式可能比这个初始动机更复杂，但这一层极大地促进了深度模型的训练。

<!-- EN -->
The motivation behind batch normalization was to avoid that a change in scaling in an early layer of the network during training impacts all the layers that follow, which then have to adapt their trainable parameters accordingly. Although the actual mode of action may be more complicated than this initial motivation, this layer considerably facilitates the training of deep models.

<!-- ZH -->
在 2D 张量的情况下，为了遵循类似地处理所有位置的卷积层原理，在所有 2D 位置上按通道进行归一化，并且 β 和 γ 仍然是 D 维向量，以便缩放/移位不依赖于 2D 位置。因此，如果要处理的张量的形状为 B×D×H ×W，则该层根据相应的 B×H ×W 切片计算 ( ˆm,vˆ )，对于 d = 1,...,D，相应地对其进行归一化，最后使用可训练参数 β 和 γ 缩放和移动其分量。

<!-- EN -->
In the case of 2D tensors, to follow the principle of convolutional layers of processing all locations similarly, the normalization is done per-channel across all 2D positions, and β and γ remain vectors of dimension D so that the scaling/shift does not depend on the 2D position. Hence, if the tensor to be processed is of shape B×D×H ×W, the layer computes ( ˆm,vˆ ), for d = 1,...,D from the correspondd ing B×H ×W slice, normalizes it accordingly, and finally scales and shifts its components with the trainable parameters β and γ.

<!-- ZH -->
d 因此，给定一个 B×D 张量，批量归一化会在 b 上对其进行归一化，并根据 d 对其进行缩放/移位，这可以实现为 γ 与 β 之和的分量乘积。给定 B×D×H ×W 张量，它会根据 d 对 b、h、w 和尺度/移位进行标准化（见图 4.9，左）。

<!-- EN -->
d So, given a B×D tensor, batch normalization normalizes it across b and scales/shifts it according to d, which can be implemented as a component-wise product by γ and a sum with β. Given a B×D×H ×W tensor, it normalizes across b,h,w and scales/shifts according to d (see Figure 4.9, left).

<!-- ZH -->
这可以根据这些维度进行概括。例如，层归一化 [Ba et al., 2016] 计算各个样本的所有组件的矩并进行归一化，并单独缩放和移动组件（见图 4.9，右）。因此，给定一个 B×D 张量，它会在 d 上进行归一化，并且也会根据相同的情况进行缩放/移位。给定一个 B×D×H ×W 张量，它在 d、h、w 上对其进行归一化，并根据相同的比例/移位。

<!-- EN -->
This can be generalized depending on these dimensions. For instance, layer normalization [Ba et al., 2016] computes moments and normalizes across all components of individual samples, and scales and shifts components individually (see Figure 4.9, right). So, given a B×D tensor, it normalizes across d and scales/shifts also according to the same. Given a B×D×H ×W tensor, it normalizes it across d,h,w and scales/shifts according to the same.

<!-- ZH -->
与批量归一化相反，由于它单独处理样本，因此层归一化在训练和测试期间的行为相同。

<!-- EN -->
Contrary to batch normalization, since it processes samples individually, layer normalization behaves the same during training and testing.

<!-- ZH -->
4.7 跳跃连接

<!-- EN -->
4.7 Skip connections

<!-- ZH -->
另一种减轻梯度消失并允许训练深层架构的技术是跳跃连接 [Long et al., 2014; Ronneberger 等人，2015]。它们本身不是层，而是一种架构设计，其中某些层的输出按原样传输到模型中的其他层，绕过中间的处理。这个未经修改的信号可以连接或添加到连接分支所在层的输入（见图 4.10）。跳跃连接的一种特殊类型是残差连接，它将信号与总和相结合，通常只跳过几层（见图 4.10，右）。

<!-- EN -->
Another technique that mitigates the vanishing gradient and allows the training of deep architectures are skip connections [Long et al., 2014; Ronneberger et al., 2015]. They are not layers per se, but an architectural design in which outputs of some layers are transported as-is to other layers further in the model, bypassing processing in between. This unmodified signal can be concatenated or added to the input of the layer the connection branches into (see Figure 4.10). A particular type of skip connections are the residual connections which combine the signal with a sum, and usually skip only a few layers (see Figure 4.10, right).

<!-- ZH -->
这种设计最理想的特性是确保即使在某个阶段进行梯度消除处理的情况下，梯度仍然会通过跳跃连接传播。特别是，残差连接允许构建多达数百层的深层模型，而关键模型，例如计算机视觉中的残差网络 [He et al., 2015]（参见第 5.2 节）和自然语言处理中的 Transformers [Vaswani et al., 2017]（参见第 5.3 节），完全由具有残差连接的层块组成。

<!-- EN -->
The most desirable property of this design is to ensure that, even in the case of gradient-killing processing at a certain stage, the gradient will still propagate through the skip connections. Residual connections, in particular, allow for the building of deep models with up to several hundred layers, and key models, such as the residual networks [He et al., 2015] in computer vision (see § 5.2), and the Transformers [Vaswani et al., 2017] in natural language processing (see § 5.3), are entirely composed of blocks of layers with residual connections.

<!-- ZH -->
… (8) f … … (7) f (6) f + (6) f (5) (4) f f (5) f (4) f (3) f (4) f (3) f + (3) f (2) f (2) f (1) f (1) f … …

<!-- EN -->
··· (8) f ··· ··· (7) f (6) f + (6) f (5) (4) f f (5) f (4) f (3) f (4) f (3) f + (3) f (2) f (2) f (1) f (1) f ··· ···

<!-- ZH -->
图 4.10：跳过连接，在此以红色突出显示

<!-- EN -->
Figure 4.10: Skip connections, highlighted in red on this

<!-- ZH -->
如图所示，在多层中传输信号不变。一些缩小和重新放大表示大小以在多个尺度上运行的架构（中心）具有跳跃连接，将网络早期部分的输出馈送到以相同尺度运行的后续层[Long et al., 2014; Ronneberger 等人，2015]。残差连接（右）是一种特殊类型的跳跃连接，它将原始信号与变换后的信号相加，通常最多绕过少数层 [He et al., 2015]。

<!-- EN -->
figure, transport the signal unchanged across multiple layers. Some architectures (center) that downscale and re-upscale the representation size to operate at multiple scales, have skip connections to feed outputs from the early parts of the network to later layers operating at the same scales [Long et al., 2014; Ronneberger et al., 2015]. The residual connections (right) are a special type of skip connections that sum the original signal to the transformed one, and usually bypass at most a handful of layers [He et al., 2015].

<!-- ZH -->
它们的作用还可以是促进模型中的多尺度推理，通过连接具有兼容大小的层，在重新扩展信号大小之前减小信号大小，例如用于语义分割（参见第 6.4 节）。在残差连接的情况下，它们还可以通过简化任务以找到差异改进而不是完整更新来促进学习。

<!-- EN -->
Their role can also be to facilitate multi-scale reasoning in models that reduce the signal size before re-expanding it, by connecting layers with compatible sizes, for instance for semantic segmentation (see § 6.4). In the case of residual connections, they may also facilitate learning by simplifying the task to finding a differential improvement instead of a full update.

<!-- ZH -->
4.8 注意力层

<!-- EN -->
4.8 Attention layers

<!-- ZH -->
在许多应用中，需要一种能够将张量中相距较远的位置处的局部信息组合起来的操作。例如，这可能是用于连贯且真实的图像合成的遥远细节，或者是段落中不同位置的单词以在自然语言处理中做出语法或语义决策。

<!-- EN -->
In many applications, there is a need for an operation able to combine local information at locations far apart in a tensor. For instance, this could be distant details for coherent and realistic image synthesis, or words at different positions in a paragraph to make a grammatical or semantic decision in Natural Language Processing.

<!-- ZH -->
全连接层无法处理大维信号，也无法处理可变大小的信号，并且卷积层无法快速传播信息。例如，通过对大空间区域进行平均来聚合卷积结果的策略会受到将多个信号混合到有限数量的维度的影响。

<!-- EN -->
Fully connected layers cannot process largedimension signals, nor signals of variable size, and convolutional layers are not able to propagate information quickly. Strategies that aggregate the results of convolutions, for instance, by averaging them over large spatial areas, suffer from mixing multiple signals into a limited number of dimensions.

<!-- ZH -->
注意力层通过计算结果张量的每个分量到输入张量的每个分量的注意力分数来专门解决这个问题，没有局部性约束，并相应地对整个张量的特征进行平均[Vaswani et al., 2017]。

<!-- EN -->
Attention layers specifically address this problem by computing an attention score for each component of the resulting tensor to each component of the input tensor, without locality constraints, and averaging the features across the full tensor accordingly [Vaswani et al., 2017].

<!-- ZH -->
尽管它们比其他层复杂得多，但它们已成为许多最新模型中的标准元素。特别是，它们是 Trans- Q Y K V A 计算 A,...,A KV 计算 Y q,1 q,N q 的关键构建块

<!-- EN -->
Even though they are substantially more complicated than other layers, they have become a standard element in many recent models. They are, in particular, the key building block of Trans- Q Y K V A Computes A,...,A KV Computes Y q,1 q,N q

<!-- ZH -->
图 4.11：注意力算子可以是内部的

<!-- EN -->
Figure 4.11: The attention operator can be inter-

<!-- ZH -->
假设将每个查询 Q 与所有 q 键 K,...,KV 进行匹配以获得归一化的注意力分数

<!-- EN -->
preted as matching every query Q with all the q keys K,...,KV to get normalized attention scores

<!-- ZH -->
1 N

<!-- EN -->
1 N

<!-- ZH -->
A,...,A KV（左，和方程 4.1），然后 avq,1 q,N 用这些分数擦除值 V,...,V KV

<!-- EN -->
A,...,A KV (left, and Equation 4.1), and then avq,1 q,N eraging the values V,...,V KV with these scores to

<!-- ZH -->
1 N

<!-- EN -->
1 N

<!-- ZH -->
计算结果 Y（右图和公式 4.2）。 q 格式，大型语言模型的主导架构。参见第 5.3 节和第 7.1 节。给定 QK • 大小为 N ×D 的查询的张量 Q，KV QK • 大小为 N ×D 的键的张量 K，以及 KV • 大小为 N ×D 的值的张量 V，注意算子计算张量 Y = att(Q,K,V )

<!-- EN -->
compute the resulting Y (right, and Equation 4.2). q formers, the dominant architecture for Large Language Models. See § 5.3 and § 7.1. Attention operator Given QK • a tensor Q of queries of size N ×D, KV QK • a tensor K of keys of size N ×D, and KV • a tensor V of values of size N ×D, the attention operator computes a tensor Y = att(Q,K,V )

<!-- ZH -->
Q V 尺寸为 N ×D。为此，它首先为每个查询索引 q 和每个键索引 k 计算一个注意力分数 A，作为查询 Q 和 q 之间的点积的 softargmax q,k 键： 1 √ exp Q ·K q k QK D A =, (4.1)

<!-- EN -->
Q V of dimension N ×D. To do so, it first computes for every query index q and every key index k an attention score A as the softargmax q,k of the dot products between the query Q and q the keys:   1 √ exp Q ·K q k QK D   A =, (4.1)

<!-- ZH -->
q,k P 1 √ exp Q ·K q l l QK D 1 √ 其中缩放因子使 QK D QK 值的范围大致保持不变，即使对于大 D 也是如此。然后，通过根据注意力分数对值进行平均来计算每个查询的检索值（见图 4.11）： X Y = A V。 (4.2)

<!-- EN -->
q,k P 1 √ exp Q ·K q l l QK D 1 √ where the scaling factor keeps the range QK D QK of values roughly unchanged even for large D. Then a retrieved value is computed for each query by averaging the values according to the attention scores (see Figure 4.11): X Y = A V. (4.2)

<!-- ZH -->
q,k k 因此，如果查询 Q 与一个键 K 的匹配程度远高于所有其他键 K，则相应的注意力分数 A 将接近于 1，并且检索到的 n,m 值 Y 将是与该 nm 键关联的值 V。但是，如果它同等地匹配多个键，则 Y 将是关联值的平均值。

<!-- EN -->
q,k k So if a query Q matches one key K far more n m than all the others, the corresponding attention score A will be close to one, and the retrieved n,m value Y will be the value V associated to that n m key. But, if it matches several keys equally, then Y will be the average of the associated values.

<!-- ZH -->
这可以实现为 T QK √ att(Q,K,V ) = softargmax V。 {z } A Y × A dropout 1/Σ k Masked M ⊙ softargmax exp × T Q K V

<!-- EN -->
n This can be implemented as   T QK √ att(Q,K,V ) = softargmax V. QK D | {z } A Y × A dropout 1/Σ k Masked M ⊙ softargmax exp × T Q K V

<!-- ZH -->
图 4.12：注意力算子 Y = att(Q,K,V )

<!-- EN -->
Figure 4.12: The attention operator Y = att(Q,K,V )

<!-- ZH -->
首先计算一个注意力矩阵 A 作为 QK 的每个查询 T softargmax，它可以在归一化之前被常量矩阵 M 掩盖。该注意力矩阵在乘以 V 以获得结果 Y 之前会经过一个 dropout 层。通过在对角线下方取满 1 并在上方取零，可以使该算子成为因果关系。

<!-- EN -->
computes first an attention matrix A as the per-query T softargmax of QK, which may be masked by a constant matrix M before the normalization. This attention matrix goes through a dropout layer before being multiplied by V to get the resulting Y. This operator can be made causal by taking M full of 1s below the diagonal and zeros above.

<!-- ZH -->
该运算符通常以两种方式扩展，如图 4.12 所示。首先，可以通过在 softargmax 归一化之前将注意力矩阵乘以布尔矩阵 M 来屏蔽注意力矩阵。例如，这允许通过在对角线下方取 M 为 1，上方为 0，从而使运算符具有因果关系，从而防止 Y 的 deq 悬置在索引 k 大于 q 的键和值上。其次，注意力矩阵在乘以 V 之前由 dropout 层（参见第 4.5 节）进行处理，在训练期间提供通常的好处。

<!-- EN -->
This operator is usually extended in two ways, as depicted in Figure 4.12. First, the attention matrix can be masked by multiplying it before the softargmax normalization by a Boolean matrix M. This allows, for instance, to make the operator causal by taking M full of 1s below the diagonal and zero above, preventing Y from deq pending on keys and values of indices k greater than q. Second, the attention matrix is processed by a dropout layer (see § 4.5) before being multiplied by V, providing the usual benefits during training.

<!-- ZH -->
由于为每个查询/密钥对计算点积，因此注意力算子的计算成本与序列长度成二次方。这恰好是有问题的，因为这些方法的一些应用需要处理数万个或更多令牌的序列。为了降低这种成本，人们进行了多种尝试，例如，将对局部窗口的密集关注与远程稀疏关注相结合[Beltagy et al., 2020]，或者线性化运算符以从矩阵乘积的关联性中受益，并在与查询相乘之前计算键值乘积[Katharopoulos et al., 2020]。

<!-- EN -->
Since a dot product is computed for every query/key pair, the computational cost of the attention operator is quadratic with the sequence length. This happens to be problematic, as some of the applications of these methods require to process sequences of tens of thousands, or more tokens. Multiple attempts have been made at reducing this cost, for instance by combining a dense attention to a local window with a longrange sparse attention [Beltagy et al., 2020], or linearizing the operator to benefit from the associativity of the matrix product and compute the key-value product before multiplying with the queries [Katharopoulos et al., 2020].

<!-- ZH -->
Y O ×W (Y | ··· |Y )

<!-- EN -->
Y O ×W (Y | ··· |Y )

<!-- ZH -->
1 H

<!-- EN -->
1 H

<!-- ZH -->
att att att att Q K V Q K V Q K V ×W ×W ×W ×W Q×W1 K×W1 V 1 ×W Q×W2 K×W2 V 2 ×W ×W3 ×W3 3 ×W4 ×W4 ×W4 H ×H Q K V X

<!-- EN -->
att att att att att Q K V Q K V Q K V ×W ×W ×W ×W Q×W1 K×W1 V 1 ×W Q×W2 K×W2 V 2 ×W ×W3 ×W3 3 ×W4 ×W4 ×W4 H ×H Q K V X

<!-- ZH -->
图4.13：多头注意力层应用

<!-- EN -->
Figure 4.13: The Multi-head Attention layer applies

<!-- ZH -->
对于每个 h= 1,...,H 对输入 Q K V 序列 X,X 的各个元素进行参数化线性变换，以获得序列 Q,K,V，这些序列由注意力算子处理以计算 Y。 h 这些 H 序列沿着特征连接，各个元素通过最后一个线性算子传递以获得最终结果序列 Y。

<!-- EN -->
for each of its h= 1,...,H heads a parametrized linear transformation to individual elements of the input Q K V sequences X,X to get sequences Q,K,V that are processed by the attention operator to compute Y. h These H sequences are concatenated along features, and individual elements are passed through one last linear operator to get the final result sequence Y.

<!-- ZH -->
多头注意力层 这个无参数注意力算子是图 4.13 所示的多头注意力层中的关键元素。该层的结构由几个超参数定义：头的数量 H，以及三个系列 H 个可训练权重矩阵 QK·W，大小为 H ×D×D、K QK·W，大小为 H ×D×D，以及 V·W，大小为 H ×D×D，分别计算来自输入的查询、键和值，以及大小为 HD ×D 的最终权重 O V 矩阵 W，以聚合每个头的结果。

<!-- EN -->
Multi-head Attention Layer This parameterless attention operator is the key element in the Multi-Head Attention layer depicted in Figure 4.13. The structure of this layer is defined by several hyper-parameters: a number H of heads, and the shapes of three series of H trainable weight matrices QK • W of size H ×D×D, K QK • W of size H ×D×D, and V • W of size H ×D×D, to compute respectively the queries, the keys, and the values from the input, and a final weight O V matrix W of size HD ×D to aggregate the per-head results.

<!-- ZH -->
它以大小为 N ×D 的 Q • X、大小为 N ×D 的 KV • X 和大小为 N ×D 的 V KV • X 作为输入，从中进行计算，对于 h = 1,...,H, Q Q K V Y = att X W,X W,X W。 h h h 这些序列 Y,...,Y 被串联起来

<!-- EN -->
It takes as input three sequences Q • X of size N ×D, KV • X of size N ×D, and V KV • X of size N ×D, from which it computes, for h = 1,...,H,  Q Q K V Y = att X W,X W,X W. h h h These sequences Y,...,Y are concatenated

<!-- ZH -->
1 H

<!-- EN -->
1 H

<!-- ZH -->
沿着特征维度，将所得序列的每个单独元素乘以 O 乘以 W 以获得最终结果：O Y = (Y | ··· | Y )W。

<!-- EN -->
along the feature dimension and each individual element of the resulting sequence is multiplied O by W to get the final result: O Y = (Y | ··· | Y )W.

<!-- ZH -->
1 H

<!-- EN -->
1 H

<!-- ZH -->
正如我们将在第 5.3 节和图 5.6 中看到的，该层用于构建两个模型子结构：自注意力块（其中三个输入 Q K V 序列 X、X 和 X 相同）和 K V 交叉注意力块（其中 X 和 X 相同）。

<!-- EN -->
As we will see in § 5.3 and in Figure 5.6, this layer is used to build two model sub-structures: self-attention blocks, in which the three input Q K V sequences X, X, and X are the same, and K V cross-attention blocks, where X and X are the same.

<!-- ZH -->
值得注意的是，注意力算子，以及因此在没有掩蔽的情况下的多头注意力层，对于键和值的排列是不变的，并且与查询的排列是等变的，因为它会类似地排列结果张量。

<!-- EN -->
It is noteworthy that the attention operator, and consequently the multi-head attention layer when there is no masking, is invariant to a permutation of the keys and values, and equivariant to a permutation of the queries, as it would permute the resulting tensor similarly.

<!-- ZH -->
4.9 Token 嵌入

<!-- EN -->
4.9 Token embedding

<!-- ZH -->
在很多情况下，我们需要将离散标记转换为向量。这可以通过嵌入层来完成，该层由一个直接将整数映射到向量的查找表组成。这样的层由两个超参数定义：可能的标记值的数量 N、输出向量的维度 D 以及一个可训练的 N ×D 权重矩阵 M。

<!-- EN -->
In many situations, we need to convert discrete tokens into vectors. This can be done with an embedding layer, which consists of a lookup table that directly maps integers to vectors. Such a layer is defined by two hyper-parameters: the number N of possible token values, and the dimension D of the output vectors, and one trainable N ×D weight matrix M.

<!-- ZH -->
给定一个维度为 D × ··· ×D 的整数张量 X 和 {0,...,N −1} 中的值作为输入

<!-- EN -->
Given as input an integer tensor X of dimension D × ··· ×D and values in {0,...,N −1}

<!-- ZH -->
1 K

<!-- EN -->
1 K

<!-- ZH -->
这样的层返回维度为 D × ··· ×D ×D 的实值张量 Y，其中

<!-- EN -->
such a layer returns a real-valued tensor Y of dimension D × ··· ×D ×D with

<!-- ZH -->
1 K

<!-- EN -->
1 K

<!-- ZH -->
∀d,...,d,

<!-- EN -->
∀d,...,d,

<!-- ZH -->
1 K

<!-- EN -->
1 K

<!-- ZH -->
Y [d,...,d ] = M[X[d,...,d ]].

<!-- EN -->
Y [d,...,d ] = M[X[d,...,d ]].

<!-- ZH -->
1 K 1 K

<!-- EN -->
1 K 1 K

<!-- ZH -->
4.10 位置编码

<!-- EN -->
4.10 Positional encoding

<!-- ZH -->
虽然全连接层的处理特定于输入张量中特征的位置以及输出张量中生成的激活的位置，但卷积层和多头注意力层并不关心张量中的绝对位置。这是它们强大的不变性和归纳偏差的关键，这有利于处理平稳信号。

<!-- EN -->
While the processing of a fully connected layer is specific to both the positions of the features in the input tensor and to the positions of the resulting activations in the output tensor, convolutional layers and Multi-Head Attention layers are oblivious to the absolute position in the tensor. This is key to their strong invariance and inductive bias, which is beneficial for dealing with a stationary signal.

<!-- ZH -->
然而，在某些情况下，这可能是一个问题，其中正确的处理必须访问绝对定位。例如，对于图像合成来说，场景的统计数据并不完全静止，或者在自然语言处理中，单词的相对位置强烈地调节句子的含义。

<!-- EN -->
However, this can be an issue in certain situations where proper processing has to access the absolute positioning. This is the case, for instance, for image synthesis, where the statistics of a scene are not totally stationary, or in natural language processing, where the relative positions of words strongly modulate the meaning of a sentence.

<!-- ZH -->
处理这个问题的标准方法是在每个位置添加或连接到特征表示，位置编码是取决于张量中位置的特征向量。这种位置编码可以作为其他层参数来学习，或者通过分析来定义。

<!-- EN -->
The standard way of coping with this problem is to add or concatenate to the feature representation, at every position, a positional encoding, which is a feature vector that depends on the position in the tensor. This positional encoding can be learned as other layer parameters, or defined analytically.

<!-- ZH -->
例如，在原始 Transformer 模型中，对于一系列 D 维向量，Vaswani 等人。 [2017] 将序列索引的编码添加为一系列不同频率的正弦和余弦： pos-enc[t,d] = t t sin if d ∈ 2N d/D T t  cos 否则，(d−1)/D T 4 with T = 10。

<!-- EN -->
For instance, in the original Transformer model, for a series of vectors of dimension D, Vaswani et al. [2017] add an encoding of the sequence index as a series of sines and cosines at various frequencies: pos-enc[t,d] =    t  sin if d ∈ 2N d/D T   t  cos otherwise, (d−1)/D T 4 with T = 10.
