# 5 架构 / 5 Architectures

<!-- ZH -->
第 5 章架构多年来，深度学习领域已经为每个应用领域开发了多种深度架构，这些架构在多个感兴趣的标准方面表现出良好的权衡：例如训练的难易程度、预测的准确性、内存占用、计算成本、可扩展性。

<!-- EN -->
Chapter 5 Architectures The field of deep learning has developed over the years for each application domain multiple deep architectures that exhibit good trade-offs with respect to multiple criteria of interest: e.g. ease of training, accuracy of prediction, memory footprint, computational cost, scalability.

<!-- ZH -->
5.1 多层感知机

<!-- EN -->
5.1 Multi-Layer Perceptrons

<!-- ZH -->
最简单的深度架构是多层感知器（MLP），它采用一系列由激活函数分隔的完全连接层的形式。请参见图 5.1 中的示例。由于历史原因，在这样的模型中，隐藏层的数量是指线性层的数量，不包括最后一层。

<!-- EN -->
The simplest deep architecture is the Multi- Layer Perceptron (MLP), which takes the form of a succession of fully connected layers separated by activation functions. See an example in Figure 5.1. For historical reasons, in such a model, the number of hidden layers refers to the number of linear layers, excluding the last one.

<!-- ZH -->
一个关键的理论结果是通用逼近定理 [Cybenko, 1989]，该定理指出，如果激活函数 σ 是连续的 Y 2 full-conn relu 10 full-conn 隐藏层 relu 25 full-conn 50 X

<!-- EN -->
A key theoretical result is the universal approxiimation theorem [Cybenko, 1989] which states that, if the activation function σ is continuous Y 2 fully-conn relu 10 fully-conn Hidden layers relu 25 fully-conn 50 X

<!-- ZH -->
图 5.1：该多层感知器作为输入

<!-- EN -->
Figure 5.1: This multi-layer perceptron takes as input

<!-- ZH -->
大小为 50 的一维张量由三个全连接层组成，输出维度分别为 25、10 和 2，前两个层后面是 ReLU 层。而且不是多项式，任何连续函数 f 都可以在一个有界并包含其边界的紧凑域上通过 l ◦σ◦l 形式的模型任意好地一致地近似，其中 l 和 l 是仿射的。这样的模型 2 1 2 是一个具有单个隐藏层的 MLP，这个结果意味着它可以近似任何有实用价值的东西。然而，如果第一个线性层输出的维度可以任意大，则该近似成立。

<!-- EN -->
a one-dimensional tensor of size 50, is composed of three fully connected layers with outputs of dimensions respectively 25, 10, and 2, the two first followed by ReLU layers. and not polynomial, any continuous function f can be approximated arbitrarily well uniformly on a compact domain, which is bounded and contains its boundary, by a model of the form l ◦σ◦l where l and l are affine. Such a model 2 1 2 is a MLP with a single hidden layer, and this result implies that it can approximate anything of practical value. However, this approximation holds if the dimension of the first linear layer’s output can be arbitrarily large.

<!-- ZH -->
尽管 MLP 很简单，但当要处理的信号维度不太大时，它仍然是一个重要的工具。

<!-- EN -->
In spite of their simplicity, MLPs remain an important tool when the dimension of the signal to be processed is not too large.

<!-- ZH -->
5.2 卷积网络

<!-- EN -->
5.2 Convolutional networks

<!-- ZH -->
处理图像的标准架构是卷积网络，或称卷积网络，它结合了多个卷积层，要么在信号大小被全连接层处理之前减小信号大小，要么输出大尺寸的 2D 信号。

<!-- EN -->
The standard architecture for processing images is a convolutional network, or convnet, that combines multiple convolutional layers, either to reduce the signal size before it can be processed by fully connected layers, or to output a 2D signal also of large size.

<!-- ZH -->
LeNet-like 用于图像分类的原始 LeNet 模型 [LeCun et al., 1998] 结合了一系列充当特征提取器角色的 2D 卷积层和最大池化层，以及一系列充当 MLP 并执行分类本身的全连接层（见图 5.2）。

<!-- EN -->
LeNet-like The original LeNet model for image classification [LeCun et al., 1998] combines a series of 2D convolutional layers and max pooling layers that play the role of feature extractor, with a series of fully connected layers which act as a MLP and perform the classification per se (see Figure 5.2).

<!-- ZH -->
这种架构是许多共享其结构且规模更大的模型的蓝图，例如 AlexNet [Krizhevsky et al., 2012] 或 VGG 系列 [Simonyan and Zisserman, 2014]。残差网络 遵循 LeNet 系列架构的标准卷积神经网络不容易扩展到深层架构并遭受 ˆ P(Y )

<!-- EN -->
This architecture was the blueprint for many models that share its structure and are simply larger, such as AlexNet [Krizhevsky et al., 2012] or the VGG family [Simonyan and Zisserman, 2014]. Residual networks Standard convolutional neural networks that follow the architecture of the LeNet family are not easily extended to deep architectures and suffer ˆ P(Y )

<!-- ZH -->
10 full-conn 分类器 relu 200 full-conn 256 reshape relu 64×2×2 maxpool k=2 64×4×4 conv-2d 特征 k=5 提取器 relu 32×8×8 maxpool k=3 32×24×24 conv-2d k=5 1×28×28 X

<!-- EN -->
10 fully-conn Classifier relu 200 fully-conn 256 reshape relu 64×2×2 maxpool k=2 64×4×4 conv-2d Feature k=5 extractor relu 32×8×8 maxpool k=3 32×24×24 conv-2d k=5 1×28×28 X

<!-- ZH -->
图 5.2：类似 LeNet 的小型网络示例

<!-- EN -->
Figure 5.2: Example of a small LeNet-like network for

<!-- ZH -->
对手写数字的 28×28 灰度图像进行分类 [LeCun et al., 1998]。它的前半部分是卷积层，交替使用卷积层本身和最大池化层，将信号维度从 28×28 标量减少到 256。它的后半部分通过一个隐藏层感知器处理这个 256 维特征向量，以计算与 10 个可能数字相对应的 10 个 logit 分数。

<!-- EN -->
classifying 28×28 grayscale images of handwritten digits [LeCun et al., 1998]. Its first half is convolutional, and alternates convolutional layers per se and max pooling layers, reducing the signal dimension from 28×28 scalars to 256. Its second half processes this 256-dimensional feature vector through a one hidden layer perceptron to compute 10 logit scores corresponding to the ten possible digits.

<!-- ZH -->
Y C×H×W relu + batchnorm C×H×W conv-2d k=1 relu batchnorm conv-2d k=3p=1 relu batchnorm C ×H×W 2 conv-2d k=1 C×H×W X

<!-- EN -->
Y C×H×W relu + batchnorm C×H×W conv-2d k=1 relu batchnorm conv-2d k=3p=1 relu batchnorm C ×H×W 2 conv-2d k=1 C×H×W X

<!-- ZH -->
图 5.3：残差块。

<!-- EN -->
Figure 5.3: A residual block.

<!-- ZH -->
来自梯度消失问题。 He 等人提出的残差网络（ResNets）。

<!-- EN -->
from the vanishing gradient problem. The residual networks, or ResNets, proposed by He et al.

<!-- ZH -->
[2015] explicitly address the issue of the van-

<!-- EN -->
[2015] explicitly address the issue of the van-

<!-- ZH -->
带有剩余连接的ishing梯度（参见§4.7），允许数百层。它们已成为计算机视觉应用程序的标准架构，并且根据层数存在多个版本。我们将详细了解 ResNet-50 的分类架构。

<!-- EN -->
ishing gradient with residual connections (see § 4.7), which allow hundreds of layers. They have become standard architectures for computer vision applications, and exist in multiple versions depending on the number of layers. We are going to look in detail at the architecture of the ResNet-50 for classification.

<!-- ZH -->
Y 4C H W × S relu + batchnorm 4C H W × S conv-2d k=1s=S k=1 relu batchnorm C H W × S conv-2d k=3s=S p=1 relu batchnorm C ×H×W S conv-2d k=1 C×H×W X

<!-- EN -->
Y 4C H W × S relu + batchnorm 4C H W × S conv-2d k=1s=S k=1 relu batchnorm C H W × S conv-2d k=3s=S p=1 relu batchnorm C ×H×W S conv-2d k=1 C×H×W X

<!-- ZH -->
图 5.4：缩小的残差块。它承认一个

<!-- EN -->
Figure 5.4: A downscaling residual block. It admits a

<!-- ZH -->
超参数S，第一个卷积层的步幅，调节张量大小的减小。与其他 ResNet 一样，它由一系列残差块组成，每个残差块结合了多个卷积层、批归一化层和 ReLU 层，并包裹在残差连接中。这样的块如图 5.3 所示。

<!-- EN -->
hyper-parameter S, the stride of the first convolution layer, which modulates the reduction of the tensor size. As other ResNets, it is composed of a series of residual blocks, each combining several convolutional layers, batch norm layers, and ReLU layers, wrapped in a residual connection. Such a block is pictured in Figure 5.3.

<!-- ZH -->
真实图像高性能的一个关键要求是传播具有大量通道的信号，以允许丰富的表示 P(Y ) 1000 full-conn 2048 reshape 2048×1×1 avgpool k=7 resblock ×2 2048×7×7 dresblock S=2 resblock ×5 1024×14×14 dresblock S=2 resblock ×3 512×28×28 dresblock S=2 resblock ×2 256×56×56 dresblock S=1 64×56×56 maxpool k=3s=2p=1 relu batchnorm 64×112×112 conv-2d k=7s=2p=3 3×224×224 X

<!-- EN -->
A key requirement for high performance with real images is to propagate a signal with a large number of channels, to allow for a rich repre- ˆ P(Y ) 1000 fully-conn 2048 reshape 2048×1×1 avgpool k=7 resblock ×2 2048×7×7 dresblock S=2 resblock ×5 1024×14×14 dresblock S=2 resblock ×3 512×28×28 dresblock S=2 resblock ×2 256×56×56 dresblock S=1 64×56×56 maxpool k=3s=2p=1 relu batchnorm 64×112×112 conv-2d k=7s=2p=3 3×224×224 X

<!-- ZH -->
图 5.5：ResNet-50 的结构 [He et al., 2015]。

<!-- EN -->
Figure 5.5: Structure of the ResNet-50 [He et al., 2015].

<!-- ZH -->
感觉。然而，卷积层的参数计数及其计算成本与通道数成二次方。该残差块通过首先使用 1×1 卷积减少通道数量，然后在减少的通道数量上使用 3×3 卷积进行空间操作，然后再次使用 1×1 卷积扩大通道数量，从而缓解了这个问题。

<!-- EN -->
sentation. However, the parameter count of a convolutional layer, and its computational cost, are quadratic with the number of channels. This residual block mitigates this problem by first reducing the number of channels with a 1×1 convolution, then operating spatially with a 3×3 convolution on this reduced number of channels, and then upscaling the number of channels, again with a 1×1 convolution.

<!-- ZH -->
网络降低信号的维数，最终计算分类的逻辑。这是通过由多个部分组成的架构来完成的，每个部分都从一个缩小的残差块开始，该残差块将信号的高度和宽度减半，并将通道数量加倍，然后是一系列残差块。这种降尺度残差块的结构与标准残差块类似，只是它需要改变张量形状的残差连接。这是通过步幅为 2 的 1×1 卷积实现的（见图 5.4）。

<!-- EN -->
The network reduces the dimensionality of the signal to finally compute the logits for the classification. This is done thanks to an architecture composed of several sections, each starting with a downscaling residual block that halves the height and width of the signal, and doubles the number of channels, followed by a series of residual blocks. Such a downscaling residual block has a structure similar to a standard residual block, except that it requires a residual connection that changes the tensor shape. This is achieved with a 1×1 convolution with a stride of two (see Figure 5.4).

<!-- ZH -->
ResNet-50 的整体结构如图 5.5 所示。它从 7×7 卷积层开始，将三通道输入图像转换为一半大小的 64 通道图像，然后是四部分残差块。令人惊讶的是，在第一部分中，没有缩小尺度，只是将通道数增加了 4 倍。最后一个残差块的输出是 2048×7×7，通过内核大小 7×7 的平均池化将其转换为维度为 2048 的向量，然后通过全连接层处理以获得最终的 logits，这里为 1000 个类。

<!-- EN -->
The overall structure of the ResNet-50 is presented in Figure 5.5. It starts with a 7×7 convolutional layer that converts the three-channel input image to a 64-channel image of half the size, followed by four sections of residual blocks. Surprisingly, in the first section, there is no downscaling, only an increase of the number of channels by a factor of 4. The output of the last residual block is 2048×7×7, which is converted to a vector of dimension 2048 by an average pooling of kernel size 7×7, and then processed through a fully-connected layer to get the final logits, here for 1000 classes.

<!-- ZH -->
5.3 注意力模型

<!-- EN -->
5.3 Attention models

<!-- ZH -->
如第 4.8 节所述，许多应用程序，特别是自然语言处理应用程序，可以从包含注意力机制的模型中受益匪浅。 Vaswani 等人提出的 Transformer 是此类任务的首选架构，它在深度学习的最新进展中发挥了重要作用。 [2017]。

<!-- EN -->
As stated in § 4.8, many applications, particularly from natural language processing, benefit greatly from models that include attention mechanisms. The architecture of choice for such tasks, which has been instrumental in recent advances in deep learning, is the Transformer proposed by Vaswani et al. [2017].

<!-- ZH -->
Transformer 最初的 Transformer，如图 5.7 所示，是为序列到序列的翻译而设计的。它结合了一个编码器和一个自回归解码器，编码器处理输入序列以获得精确的表示，自回归解码器生成结果序列的每个标记，给定编码器的输入序列表示和到目前为止生成的输出标记。

<!-- EN -->
Transformer The original Transformer, pictured in Figure 5.7, was designed for sequence-to-sequence translation. It combines an encoder that processes the input sequence to get a refined representation, and an autoregressive decoder that generates each token of the result sequence, given the encoder’s representation of the input sequence and the output tokens generated so far.

<!-- ZH -->
正如第 5.2 节中的残差卷积网络一样，Transformer 的编码器和解码器都是由残差连接构建的复合块序列。 • 图5.6 顶部所示的前馈块是一个隐藏层MLP，前面是一层归一化层。它可以分别更新每个位置的表示。

<!-- EN -->
As the residual convolutional networks of § 5.2, both the encoder and the decoder of the Transformer are sequences of compounded blocks built with residual connections. • The feed-forward block, pictured at the top of Figure 5.6 is a one hidden layer MLP, preceded by a layer normalization. It can update representations at every position separately.

<!-- ZH -->
Y + dropout 完全连接 gelu 完全连接 层规范 QKV X Y + mha Q K V Q K V 层规范 QKV Q KV X

<!-- EN -->
Y + dropout fully-conn gelu fully-conn layernorm QKV X Y + mha Q K V Q K V layernorm QKV Q KV X

<!-- ZH -->
图 5.6：前馈块（顶部），自注意力

<!-- EN -->
Figure 5.6: Feed-forward block (top), self-attention

<!-- ZH -->
块（左下）和交叉注意块（右下）。 Radford 等人提出的这些特定结构。 [2018] 与 Vaswani 等人的原始架构略有不同。 [2017]，特别是通过首先在残差块中进行层归一化。

<!-- EN -->
block (bottom left) and cross-attention block (bottom right). These specific structures proposed by Radford et al. [2018] differ slightly from the original architecture of Vaswani et al. [2017], in particular by having the layer normalization first in the residual blocks.

<!-- ZH -->
^ P(Y ),...,P(Y |Y )

<!-- EN -->
ˆ P(Y ),...,P(Y |Y )

<!-- ZH -->
1 S s<S

<!-- EN -->
1 S s<S

<!-- ZH -->
S×V 全连接 S×D ffw 交叉攻击 Q KV 解码器因果自攻击 ×N pos-enc + S×D 嵌入 S 0,Y,...,Y

<!-- EN -->
S×V fully-conn S×D ffw cross-att Q KV Decoder causal self-att ×N pos-enc + S×D embed S 0,Y,...,Y

<!-- ZH -->
1 S−1

<!-- EN -->
1 S−1

<!-- ZH -->
Z,...,Z

<!-- EN -->
Z,...,Z

<!-- ZH -->
1 T

<!-- EN -->
1 T

<!-- ZH -->
T×D ffw self-att Encoder ×N pos-enc + T×D embed T X,...,X

<!-- EN -->
T×D ffw self-att Encoder ×N pos-enc + T×D embed T X,...,X

<!-- ZH -->
1 T

<!-- EN -->
1 T

<!-- ZH -->
图 5.7：原始编码器-解码器 Transformer

<!-- EN -->
Figure 5.7: Original encoder-decoder Transformer

<!-- ZH -->
序列到序列翻译模型 [Vaswani et al., 2017]。 • 自注意力块（如图 5.6 左下角所示）是一个多头注意力层（参见第 4.8 节），它在全局范围内重新组合信息，允许任何位置从任何其他位置收集信息，之前是层归一化。该块可以通过在注意层中使用适当的掩码来实现因果关系，如第 4.8 节中所述。交叉注意块（如图 5.6 右下角所示）类似，只是它采用两个序列作为输入，一个用于计算查询，一个用于计算键和值。

<!-- EN -->
model for sequence-to-sequence translation [Vaswani et al., 2017]. • The self-attention block, pictured on the bottom left of Figure 5.6, is a Multi-Head Attention layer (see § 4.8), that recombines information globally, allowing any position to collect information from any other positions, preceded by a layer normalization. This block can be made causal by using an adequate mask in the attention layer, as described in § 4.8 • The cross-attention block, pictured on the bottom right of Figure 5.6, is similar except that it takes as input two sequences, one to compute the queries and one to compute the keys and values.

<!-- ZH -->
Transformer 的编码器（见图 5.7，底部）使用嵌入层对离散标记 X,...X 的输入序列进行重新编码

<!-- EN -->
The encoder of the Transformer (see Figure 5.7, bottom), recodes the input sequence of discrete tokens X,...X with an embedding layer

<!-- ZH -->
1 T

<!-- EN -->
1 T

<!-- ZH -->
（参见第 4.9 节），并添加位置编码（参见第 4.10 节），然后用几个自注意力块对其进行处理以生成精炼的表示 Z,...,Z。

<!-- EN -->
(see § 4.9), and adds a positional encoding (see § 4.10), before processing it with several selfattention blocks to generate a refined representation Z,...,Z.

<!-- ZH -->
1 T

<!-- EN -->
1 T

<!-- ZH -->
解码器（参见图 5.7，顶部）将结果标记的序列 Y,...,Y 作为输入

<!-- EN -->
The decoder (see Figure 5.7, top), takes as input the sequence Y,...,Y of result tokens

<!-- ZH -->
1 S−1

<!-- EN -->
1 S−1

<!-- ZH -->
到目前为止产生的，类似地通过嵌入层对它们进行重新编码，添加位置编码，并通过交替因果自注意力块和交叉注意力块对其进行处理，以得到 ˆ P(X ),...,P(X |X )

<!-- EN -->
produced so far, similarly recodes them through an embedding layer, adds a positional encoding, and processes it through alternating causal selfattention blocks and cross-attention blocks to ˆ P(X ),...,P(X |X )

<!-- ZH -->
1 T t<T

<!-- EN -->
1 T t<T

<!-- ZH -->
T×V fully-conn T×D ffw causal self-att ×N pos-enc + T×D embed T 0,X,...,X

<!-- EN -->
T×V fully-conn T×D ffw causal self-att ×N pos-enc + T×D embed T 0,X,...,X

<!-- ZH -->
1 T−1

<!-- EN -->
1 T−1

<!-- ZH -->
图 5.8：GPT 模型 [Radford 等人，2018]。

<!-- EN -->
Figure 5.8: GPT model [Radford et al., 2018].

<!-- ZH -->
产生预测下一个标记的逻辑。这些交叉注意力块根据编码器的结果表示 Z,...,Z 计算它们的键和值，这允许生成结果

<!-- EN -->
produce the logits predicting the next tokens. These cross-attention blocks compute their keys and values from the encoder’s result representation Z,...,Z, which allows the resulting se-

<!-- ZH -->
1 T

<!-- EN -->
1 T

<!-- ZH -->
序列是原始序列 X,...,X 的函数。

<!-- EN -->
quence to be a function of the original sequence X,...,X.

<!-- ZH -->
1 T

<!-- EN -->
1 T

<!-- ZH -->
正如我们在第 3.2 节中看到的那样，因果关系确保可以通过最小化整个序列上求和的交叉熵来训练这样的模型。生成式预训练 Transformer 生成式预训练 Transformer (GPT)

<!-- EN -->
As we saw in § 3.2 being causal ensures that such a model can be trained by minimizing the cross-entropy summed across the full sequence. Generative Pre-trained Transformer The Generative Pre-trained Transformer (GPT)

<!-- ZH -->
[Radford et al., 2018, 2019], pictured in Figure 5.8

<!-- EN -->
[Radford et al., 2018, 2019], pictured in Figure 5.8

<!-- ZH -->
is a pure autoregressive model that consists of a succession of causal self-attention blocks, hence a causal version of the original Transformer encoder.此类模型的扩展性非常好，可训练参数高达数千亿个

<!-- EN -->
is a pure autoregressive model that consists of a succession of causal self-attention blocks, hence a causal version of the original Transformer encoder. This class of models scales extremely well, up to hundreds of billions of trainable parameters

<!-- ZH -->
[Brown et al., 2020]. We will come back to their

<!-- EN -->
[Brown et al., 2020]. We will come back to their

<!-- ZH -->
用于第 7.1 节中的文本生成。 Vision Transformer Transformers have been put to use for image classification with the Vision Transformer (ViT) model [Dosovitskiy et al., 2020] (see Figure 5.9).它将三通道输入图像分割成分辨率为 P ×P 的 M 个块，然后将其展平以创建向量序列 X,...,X

<!-- EN -->
use for text generation in § 7.1. Vision Transformer Transformers have been put to use for image classification with the Vision Transformer (ViT) model [Dosovitskiy et al., 2020] (see Figure 5.9). It splits the three-channel input image into M patches of resolution P ×P, which are then flattened to create a sequence of vectorsX,...,X

<!-- ZH -->
1 M

<!-- EN -->
1 M

<!-- ZH -->
形状为M×3P的2个。该序列将 E 2 乘以形状为 3P ×D 的可训练矩阵 W，将其映射到 M ×D 序列，该序列与一个可训练向量 E 连接。然后，通过多个自注意力块对所得 0 (M + 1)×D 序列 E,...,E 进行处理 0 M 。

<!-- EN -->
2 of shape M ×3P. This sequence is multiplied E 2 by a trainable matrix W of shape 3P ×D to map it to an M ×D sequence, to which is concatenated one trainable vector E. The resulting 0 (M + 1)×D sequence E,...,E is then pro- 0 M cessed through multiple self-attention blocks.

<!-- ZH -->
参见第 5.3 节和图 5.6。结果序列中的第一个元素 Z，对应于 E，并且与图像的任何部分不关联 0，最终被处理 ^ P(Y ) C full-conn gelu MLP full-conn readout gelu full-conn D Z,Z,...,Z 0 1 M (M+ 1)×D ffw self-att ×N pos-enc + (M+ 1)×D E,E,...,E 0 1 M E E ×W 0 图像编码器 2 M×3P X,...,X

<!-- EN -->
See § 5.3 and Figure 5.6. The first element Z in the resultant sequence, 0 which corresponds to E and is not associated 0 with any part of the image, is finally processed ˆ P(Y ) C fully-conn gelu MLP fully-conn readout gelu fully-conn D Z,Z,...,Z 0 1 M (M+ 1)×D ffw self-att ×N pos-enc + (M+ 1)×D E,E,...,E 0 1 M E E ×W 0 Image encoder 2 M×3P X,...,X

<!-- ZH -->
1 M

<!-- EN -->
1 M

<!-- ZH -->
图 5.9：Vision Transformer 模型 [Dosovitskiy

<!-- EN -->
Figure 5.9: Vision Transformer model [Dosovitskiy

<!-- ZH -->
等人，2020]。通过两个隐藏层 MLP 得到最终的 C logits。 Devlin 等人引入了这样一个标记，用于读取类别预测。

<!-- EN -->
et al., 2020]. by a two-hidden-layer MLP to get the final C logits. Such a token, added for a readout of a class prediction, was introduced by Devlin et al.

<!-- ZH -->
[2018] in the BERT model and is referred to as a

<!-- EN -->
[2018] in the BERT model and is referred to as a

<!-- ZH -->
CLS 代币。

<!-- EN -->
CLS token.
