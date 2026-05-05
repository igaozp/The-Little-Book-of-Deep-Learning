# 6 预测 / 6 Prediction

<!-- ZH -->
第 6 章 预测 第一类应用，例如人脸识别、情感分析、对象检测或语音识别，需要从可用信号中预测未知值。

<!-- EN -->
Chapter 6 Prediction A first category of applications, such as face recognition, sentiment analysis, object detection, or speech recognition, requires predicting an unknown value from an available signal.

<!-- ZH -->
6.1 图像去噪

<!-- EN -->
6.1 Image denoising

<!-- ZH -->
深度模型在图像处理中的直接应用是利用图像统计结构中的冗余来从退化中恢复。灰度图片中的向日葵花瓣可以以高置信度进行着色，而几何形状的纹理（例如低光、颗粒状图片上的桌子）可以通过在可能均匀的大区域上进行平均来校正。

<!-- EN -->
A direct application of deep models to image processing is to recover from degradation by utilizing the redundancy in the statistical structure of images. The petals of a sunflower in a grayscale picture can be colored with high confidence, and the texture of a geometric shape such as a table on a low-light, grainy picture can be corrected by averaging it over a large area likely to be uniform.

<!-- ZH -->
去噪自动编码器是一种模型，它以退化信号 X 作为输入并计算原始信号 X 的估计。对于图像，它是一个可以集成跳跃连接的卷积网络，特别是组合模型早期和晚期获得的相同分辨率的表示以及注意力层，以方便考虑彼此相距较远的元素。

<!-- EN -->
A denoising autoencoder is a model that takes ˜ a degraded signal X as input and computes an estimate of the original signal X. For images, it is a convolutional network that may integrate skip-connections, in particular to combine representations at the same resolution obtained early and late in the model, as well as attention layers to facilitate taking into account elements that are far away from each other.

<!-- ZH -->
这样的模型是通过收集大量干净样本及其降级输入来训练的。后者可以在低光或聚焦不足等退化条件下捕获，也可以通过算法生成，例如通过将干净的样本转换为灰度、减小其大小或使用有损压缩方法对其进行积极压缩。

<!-- EN -->
Such a model is trained by collecting a large number of clean samples paired with their degraded inputs. The latter can be captured in degraded conditions, such as low-light or inadequate focus, or generated algorithmically, for instance, by converting the clean sample to grayscale, reducing its size, or aggressively compressing it with a lossy compression method.

<!-- ZH -->
去噪自动编码器的标准训练过程使用所有像素的 MSE 损失函数求和，在这种情况下，模型的目标是计算最佳平均干净图像，给定退化的图像，即 E[X | X]。当 X 不完全由 X 决定时，这个量可能会出现问题，在这种情况下，生成的信号的某些部分可能是不切实际的、模糊的平均值。

<!-- EN -->
The standard training procedure for denoising autoencoders uses the MSE loss summed across all pixels, in which case the model aims at computing the best average clean picture, given the ˜ degraded one, that is E[X | X]. This quantity may be problematic when X is not completely ˜ determined by X, in which case some parts of the generated signal may be an unrealistic, blurry average.

<!-- ZH -->
6.2 图像分类

<!-- EN -->
6.2 Image classification

<!-- ZH -->
图像分类是从图像中提取语义的最简单策略，包括在给定输入图像的情况下，从有限的、预定义数量的类别中预测类别。此任务的标准模型是卷积网络，例如 ResNets（参见第 5.2 节），以及基于注意力的模型，例如 ViT（参见第 5.3 节）。

<!-- EN -->
Image classification is the simplest strategy for extracting semantics from an image and consists of predicting a class from a finite, predefined number of classes, given an input image. The standard models for this task are convolutional networks, such as ResNets (see § 5.2), and attention-based models such as ViT (see § 5.3).

<!-- ZH -->
这些模型生成一个 logits 向量，其维度与类的数量一样多。训练过程只是最小化交叉熵损失函数（参见第 3.1 节）。通常，可以通过数据增强来提高性能，数据增强包括使用手工设计的随机变换修改训练样本，这些变换不会改变图像的语义内容，例如裁剪、缩放、镜像或颜色变化。

<!-- EN -->
These models generate a vector of logits with as many dimensions as there are classes. The training procedure simply minimizes the cross-entropy loss (see § 3.1). Usually, performance can be improved with data augmentation, which consists of modifying the training samples with hand-designed random transformations that do not change the semantic content of the image, such as cropping, scaling, mirroring, or color changes.

<!-- ZH -->
6.3 目标检测

<!-- EN -->
6.3 Object detection

<!-- ZH -->
图像理解的一个更复杂的任务是对象检测，其目标是在给定输入图像的情况下预测感兴趣对象的类别和位置。对象位置被形式化为矩形边界框的四个坐标 (x,y,x,y)，与每个训练图像关联的基本事实是此类边界框的列表，每个边界框都标有其中包含的对象的类别。

<!-- EN -->
A more complex task for image understanding is object detection, in which the objective is, given an input image, to predict the classes and positions of objects of interest. An object position is formalized as the four coordinates (x,y,x,y ) of a rectangular bound- 1 2 ing box, and the ground truth associated with each training image is a list of such bounding boxes, each labeled with the class of the object contained therein.

<!-- ZH -->
解决此任务的标准方法，例如通过单次检测器 (SSD) [Liu et al., 2015]），是使用卷积神经网络生成一系列图像表示 Z，大小为 D ×H ×W，s = s 1,...,S，空间分辨率 H × s W 降低至 1×1fors = S（见图 6.1）。这些张量中的每个 s 都完全覆盖输入图像，因此 h,w 索引对应于将图像晶格划分为规则正方形，当 s 增加时，规则正方形会变得更粗糙。

<!-- EN -->
The standard approach to solve this task, for instance, by the Single Shot Detector (SSD) [Liu et al., 2015]), is to use a convolutional neural network that produces a sequence of image representations Z of size D ×H ×W, s = s 1,...,S, with decreasing spatial resolution H × s W down to1×1fors = S (see Figure 6.1). Each s of these tensors covers the input image in full, so the h,w indices correspond to a partitioning of the image lattice into regular squares that gets coarser when s increases.

<!-- ZH -->
如第 4.2 节和图 4.4 所示，由于卷积层的连续性，特征向量 (Z [0,h,w],...,Z [D −1,h,w]) s 是图像区域的描述符，称为其 X Z 1 Z 2 Z S−1 Z S......

<!-- EN -->
As seen in § 4.2, and illustrated in Figure 4.4, due to the succession of convolutional layers, a feature vector (Z [0,h,w],...,Z [D −1,h,w]) s is a descriptor of an area of the image, called its X Z 1 Z 2 Z S−1 Z S......

<!-- ZH -->
图 6.1：卷积目标检测器处理

<!-- EN -->
Figure 6.1: A convolutional object detector processes the

<!-- ZH -->
输入图像以生成一系列分辨率递减的表示。它在每个尺度 s 上为每个 h,w 计算预定义数量的边界框，这些边界框的中心位于与该单元相对应的图像区域中，并且其大小适合其感受野。每个预测均采用估计值 (^x,x^,y^,y^) 的形式，由上面的红色框 1 2 1 2 表示，以及 C+ 1 个感兴趣类别的 logits 向量，以及一个附加的“无对象”类别。

<!-- EN -->
input image to generate a sequence of representations of decreasing resolutions. It computes for every h,w, at every scale s, a pre-defined number of bounding boxes whose centers are in the image area corresponding to that cell, and whose sizes are such that they fit in its receptive field. Each prediction takes the form of the estimates (ˆx,xˆ,yˆ,yˆ ), represented by the red boxes 1 2 1 2 above, and a vector of C+ 1 logits for the C classes of interest, and an additional “no object” class.

<!-- ZH -->
图 6.2：使用 Single- 进行物体检测的示例

<!-- EN -->
Figure 6.2: Examples of object detection with the Single-

<!-- ZH -->
射击探测器 [Liu et al., 2015]。感受野，比这个正方形大，但以它为中心。这导致任何边界框 (x,x,y ) 与 1 2 1 2 a s,h,w 的明确匹配，分别由 max(x − 2 y +y x +x 1 2 1 2 x,y −y ) 和 确定。

<!-- EN -->
Shot Detector [Liu et al., 2015]. receptive field, that is larger than this square but centered on it. This results in a non-ambiguous matching of any bounding box (x,x,y ) to 1 2 1 2 a s,h,w, determined respectively by max(x − 2 y +y x +x 1 2 1 2 x,y −y ), and.

<!-- ZH -->
1 2 1 2 通过添加 S 个卷积层来实现检测，每个卷积层处理一个 Z 并计算每个张量索引 h,w、边界框的坐标和相关的 logits。如果有 C 对象类别，则有 C+ 1 个 logits，另外一个代表“无对象”。因此，每个附加卷积层都有 4 +C+ 1 个输出通道。 SSD 算法特别为每个 s、h、w 生成多个边界框，每个边界框专用于硬编码的长宽比范围。

<!-- EN -->
1 2 1 2 Detection is achieved by adding S convolutional layers, each processing a Z and computing, for s every tensor indices h,w, the coordinates of a bounding box and the associated logits. If there are C object classes, there are C+ 1 logits, the additional one standing for “no object.” Hence, each additional convolution layer has 4 +C+ 1 output channels. The SSD algorithm in particular generates several bounding boxes per s,h,w, each dedicated to a hard-coded range of aspect ratios.

<!-- ZH -->
用于对象检测的训练集的创建成本很高，因为用边界框进行标记需要缓慢的人工干预。为了缓解这个问题，标准方法是微调在大型分类数据集（例如原始 SSD 的 VGG-16）上预训练的卷积模型，并用额外的卷积层替换其最终的全连接层。令人惊讶的是，经过分类训练的模型仅学习可重新用于对象检测的特征表示，即使该任务涉及几何量的回归。

<!-- EN -->
Training sets for object detection are costly to create, since the labeling with bounding boxes requires a slow human intervention. To mitigate this issue, the standard approach is to fine-tune a convolutional model that has been pre-trained on a large classification dataset such as VGG-16 for the original SSD, and to replace its final fullyconnected layers with additional convolutional ones. Surprisingly, models trained for classification only learn feature representations that can be repurposed for object detection, even though that task involves the regression of geometric quantities.

<!-- ZH -->
在训练期间，每个真实边界框都与其 h,w 相关联，并引入一个损失函数项，该损失函数项由 logits 的交叉熵损失函数和边界框坐标的回归损失函数（例如 MSE）组成。其他没有边界框匹配的 s,h,w 会引发仅交叉熵惩罚来预测“无对象”类。

<!-- EN -->
During training, every ground-truth bounding box is associated with its,h,w, and induces a loss term composed of a cross-entropy loss for the logits, and a regression loss such as MSE for the bounding box coordinates. Every other s,h,w free of bounding-box match induces a cross-entropy only penalty to predict the class “no object”.

<!-- ZH -->
6.4 语义分割

<!-- EN -->
6.4 Semantic segmentation

<!-- ZH -->
图像理解的最细粒度预测任务是语义分割，其中包括为每个像素预测其所属对象的类别。这可以通过标准卷积神经网络来实现，该网络输出具有与类一样多的通道的卷积图，并携带每个像素的估计逻辑数。

<!-- EN -->
The finest-grain prediction task for image understanding is semantic segmentation, which consists of predicting, for each pixel, the class of the object to which it belongs. This can be achieved with a standard convolutional neural network that outputs a convolutional map with as many channels as classes, carrying the estimated logits for every pixel.

<!-- ZH -->
例如，虽然标准残差网络可以生成与其输入具有相同分辨率的密集输出，但对于目标检测，该任务需要在多个尺度上进行操作。这是必要的，以便任何对象或信息丰富的子部分，无论其大小如何，都可以通过单个张量位置的特征表示在模型中的某个位置捕获。因此，此任务的标准架构使用一系列卷积层缩小图像以增加激活的感受野，并使用一系列转置卷积层或其他放大方法（例如双线性插值）重新放大图像，以进行高分辨率预测。

<!-- EN -->
While a standard residual network, for instance, can generate a dense output of the same resolution as its input, as for object detection, this task requires operating at multiple scales. This is necessary so that any object, or sufficiently informative sub-part, regardless of its size, is captured somewhere in the model by the feature representation at a single tensor position. Hence, standard architectures for this task downscale the image with a series of convolutional layers to increase the receptive field of the activations, and re-upscale it with a series of transposed convolutional layers, or other upscaling methods such as bilinear interpolation, to make the prediction at high resolution.

<!-- ZH -->
然而，严格的缩小-放大架构不允许以精细的速度运行

<!-- EN -->
However, a strict downscaling-upscaling architecture does not allow for operating at a fine

<!-- ZH -->
图 6.3：语义分割结果

<!-- EN -->
Figure 6.3: Semantic segmentation results with the

<!-- ZH -->
金字塔场景解析网络 [Zhao et al., 2016]。在进行最终预测时会出现颗粒状的情况，因为所有信号在某个时刻都通过低分辨率表示进行传输。应用这种缩小-放大的模型通过在缩小之前的特定分辨率的层到放大之后的相同分辨率的层之间跳过连接来连续缓解这些问题[Long et al., 2014; Ronneberger 等人，2015]。

<!-- EN -->
Pyramid Scene Parsing Network [Zhao et al., 2016]. grain when making the final prediction, since all the signal has been transmitted through a lowresolution representation at some point. Models that apply such downscaling-upscaling serially mitigate these issues with skip connections from layers at a certain resolution, before downscaling, to layers at the same resolution, after upscaling [Long et al., 2014; Ronneberger et al., 2015].

<!-- ZH -->
并行执行此操作的模型，在卷积主干之后，在进行最终的每像素预测之前，在放大后连接所得的多尺度表示[Zhao et al., 2016]。训练是通过对所有像素求和的标准交叉熵来实现的。对于目标检测，训练可以从在大规模图像分类数据集上预先训练的网络开始，以弥补分割地面实况的有限可用性。

<!-- EN -->
Models that do it in parallel, after a convolutional backbone, concatenate the resulting multi-scale representation after upscaling, before making the final per-pixel prediction [Zhao et al., 2016]. Training is achieved with a standard crossentropy summed over all the pixels. As for object detection, training can start from a network pre-trained on a large-scale image classification dataset to compensate for the limited availability of segmentation ground truth.

<!-- ZH -->
6.5 语音识别

<!-- EN -->
6.5 Speech recognition

<!-- ZH -->
语音识别包括将声音样本转换为单词序列。历史上有很多解决这个问题的方法，但概念上简单且最近由 Radford 等人提出的一种方法。 [2022] 包括将其转换为序列到序列的转换，然后使用标准的基于注意力的 Transformer 来解决它，如第 5.3 节中所述。

<!-- EN -->
Speech recognition consists of converting a sound sample into a sequence of words. There have been plenty of approaches to this problem historically, but a conceptually simple and recent one proposed by Radford et al. [2022] consists of casting it as a sequence-to-sequence translation and then solving it with a standard attentionbased Transformer, as described in § 5.3.

<!-- ZH -->
他们的模型首先将声音信号转换为频谱图，该频谱图是一个一维序列 T ×D，在每个时间步长编码 D 个频带中的能量向量。关联的文本使用 BPE 分词器进行编码（参见第 3.2 节）。

<!-- EN -->
Their model first converts the sound signal into a spectrogram, which is a one-dimensional series T ×D, that encodes at every time step a vector of energies in D frequency bands. The associated text is encoded with the BPE tokenizer (see § 3.2).

<!-- ZH -->
频谱图通过几个一维卷积层进行处理，并将得到的表示输入到 Transformer 的编码器中。解码器直接生成离散的标记序列，其对应于训练期间考虑的可能任务之一。

<!-- EN -->
The spectrogram is processed through a few 1D convolutional layers, and the resulting representation is fed into the encoder of the Transformer. The decoder directly generates a discrete sequence of tokens, that correspond to one of the possible tasks considered during training.

<!-- ZH -->
考虑多个目标：英语或非英语文本的转录、从任何语言到英语的翻译或非语音序列的检测，例如背景音乐或环境噪音。这种方法允许利用极其庞大的数据集，将多种类型的声源与不同的地面事实相结合。

<!-- EN -->
Multiple objectives are considered: transcription of English or non-English text, translation from any language to English, or detection of nonspeech sequences, such as background music or ambient noise. This approach allows leveraging extremely large datasets that combine multiple types of sound sources with diverse ground truths.

<!-- ZH -->
值得注意的是，尽管这种方法的最终目标是在给定输入信号的情况下产生尽可能确定的翻译，但它形式上是对声音样本条件下的文本分布进行采样，因此是一个合成过程。事实上，解码器与第 7.1 节的生成模型极其相似。

<!-- EN -->
It is noteworthy that even though the ultimate goal of this approach is to produce a translation as deterministic as possible given the input signal, it is formally the sampling of a text distribution conditioned on a sound sample, hence a synthesis process. The decoder is, in fact, extremely similar to the generative model of § 7.1.

<!-- ZH -->
6.6 文本-图像表示

<!-- EN -->
6.6 Text-image representations

<!-- ZH -->
图像理解的强大方法包括学习一致的图像和文本表示，这样图像或其文本描述将映射到相同的特征向量。 Radford等人提出的对比语言-图像预训练（CLIP）。 [2021]组合了图像编码器f（ViT）和文本编码器g（GPT）。两者均参见第 5.3 节。

<!-- EN -->
A powerful approach to image understanding consists of learning consistent image and text representations, such that an image, or a textual description of it, would be mapped to the same feature vector. The Contrastive Language-Image Pre-training (CLIP) proposed by Radford et al. [2021] combines an image encoder f, which is a ViT, and a text encoder g, which is a GPT. See § 5.3 for both.

<!-- ZH -->
为了将 GPT 重新用作文本编码器，而不是标准的自回归模型，他们向输入序列添加了“句子结尾”标记，并使用最后一层中该标记的表示作为嵌入。其尺寸在 512 到 1024 之间，具体取决于配置。

<!-- EN -->
To repurpose a GPT as a text encoder, instead of a standard autoregressive model, they add an “end of sentence” token to the input sequence, and use the representation of this token in the last layer as the embedding. Its dimension is between 512 and 1024, depending on the configuration.

<!-- ZH -->
这两个模型是使用从互联网收集的 4 亿个图像文本对 (i,t ) k 的数据集从头开始训练的。训练过程遵循标准小批量随机梯度下降方法，但依赖于对比损失函数。为小批量中的 N 对中的每个图像和每个文本计算嵌入，并且不仅在每对的文本和图像嵌入之间计算余弦相似性度量，而且在跨对之间计算余弦相似性度量，从而产生相似性分数的 N ×N 矩阵：l = f(i )·g(t ), m = 1,...,N,n = 1,...,N。

<!-- EN -->
Those two models are trained from scratch using a dataset of 400 million image-text pairs (i,t ) k collected from the internet. The training procedure follows the standard mini-batch stochastic gradient descent approach but relies on a contrastive loss. The embeddings are computed for every image and every text of the N pairs in the mini-batch, and a cosine similarity measure is computed not only between text and image embeddings from each pair, but also across pairs, resulting in an N ×N matrix of similarity scores: l = f(i )·g(t ), m = 1,...,N,n = 1,...,N.

<!-- ZH -->
m,n m n 使用交叉熵训练模型，使得 ∀n 值 l,...,l 解释为 logit 1,n N,n 分数预测 n，对于 l,...,l 也类似。 n,1 n,N 这意味着 ∀n,m, s.t. n ̸= m 相似度 l 明确大于 l 和 n,n,m l。

<!-- EN -->
m,n m n The model is trained with cross-entropy so that, ∀n the values l,...,l interpreted as logit 1,n N,n scores predict n, and similarly for l,...,l. n,1 n,N This means that ∀n,m, s.t. n ̸= m the similarity l is unambiguously greater than bothl and n,n,m l.

<!-- ZH -->
m,n 经过训练后，该模型可用于进行零样本预测，即在没有训练示例的情况下对信号进行分类，通过定义一系列带有文本描述的候选类，并计算图像嵌入与每个描述的嵌入的相似度（见图 6.4）。

<!-- EN -->
m,n When it has been trained, this model can be used to do zero-shot prediction, that is, classifying a signal in the absence of training examples by defining a series of candidate classes with text descriptions, and computing the similarity of the embedding of an image with the embedding of each of those descriptions (see Figure 6.4).

<!-- ZH -->
此外，由于文本描述通常很详细，因此这样的模型必须捕获更丰富的图像表示，并拾取超出分类所需的线索。这意味着在具有挑战性的数据集上表现出色，例如 ImageNet Adversarial [Hendrycks et al., 2019]，该数据集专门设计用于降低或删除标准预测器所依赖的线索。

<!-- EN -->
Additionally, since the textual descriptions are often detailed, such a model has to capture a richer representation of images and pick up cues beyond what is necessary for instance for classification. This translates to excellent performance on challenging datasets such as ImageNet Adversarial [Hendrycks et al., 2019] which was specifically designed to degrade or erase cues on which standard predictors rely.

<!-- ZH -->
图 6.4：CLIP 文本图像嵌入 [Radford

<!-- EN -->
Figure 6.4: The CLIP text-image embedding [Radford

<!-- ZH -->
et al., 2021] 通过预测哪个类描述嵌入与图像嵌入最一致，允许零样本预测。

<!-- EN -->
et al., 2021] allows for zero-shot prediction by predicting which class description embedding is the most consistent with the image embedding.

<!-- ZH -->
6.7 强化学习

<!-- EN -->
6.7 Reinforcement learning

<!-- ZH -->
许多问题，例如策略游戏或机器人控制，可以用离散时间状态过程 S 和奖励过程 R 来形式化，t 可以通过选择动作 A 来调节。如果 t S 是马尔可夫的，这意味着它单独携带 t 与直到该时刻的所有过去状态一样多的关于未来的信息，这样的对象是马尔可夫决策过程 (MDP)。

<!-- EN -->
Many problems, such as strategy games or robotic control, can be formalized with a discretetime state process S and reward process R that t can be modulated by choosing actions A. If t S is Markovian, meaning that it carries alone t as much information about the future as all the past states until that instant, such an object is a Markovian Decision Process (MDP).

<!-- ZH -->
给定 MDP，目标通常是找到一个策略 π，使得 A = π(S ) 最大化回报的 t 期望，这是累积的折扣奖励：   X t   E γ R，t t≥0 对于折扣因子 0 < γ < 1。

<!-- EN -->
Given an MDP, the objective is classically to find a policy π such that A = π(S ) maximizes the t expectation of the return, which is an accumulated discounted reward:   X t   E γ R, t t≥0 for a discount factor 0 < γ < 1.

<!-- ZH -->
这是强化学习（RL）的标准设置，可以通过引入最优状态动作价值函数 Q(s,a) 来计算，该函数是我们在状态 s 执行动作 a 并遵循最优策略的期望回报。它提供了一种将最优策略计算为 π(s) = argmax Q(s,a) 的方法，并且由于马尔可夫假设，它验证了贝尔曼方程：Q(s,a) = (6.1)

<!-- EN -->
This is the standard setup of Reinforcement Learning (RL), and it can be worked out by introducing the optimal state-action value function Q(s,a) which is the expected return if we execute action a in state s, and then follow the optimal policy. It provides a means to compute the optimal policy as π(s) = argmax Q(s,a), and, a thanks to the Markovian assumption, it verifies the Bellman equation: Q(s,a) = (6.1)

<!-- ZH -->
′ E R +γmaxQ(S,a ) S = s,A = a, t+1 t ′ a 我们可以设计一个程序来训练参数模型 Q(·,·;w)。为了应用这个框架来玩经典的 Atari 视频游戏，Mnih 等人。 [2015]对S使用时间t处的帧和之前的三个帧的连续串联，以便马尔可夫假设是合理的，并对Q使用称为深度Q网络（DQN）的模型，该模型由两个卷积层和一个全连接层组成，每个动作一个输出值，遵循LeNet的经典结构（参见第5.2节）。

<!-- EN -->
  ′ E R +γmaxQ(S,a ) S = s,A = a, t+1 t ′ a from which we can design a procedure to train a parametric model Q(·,·;w). To apply this framework to play classical Atari video games, Mnih et al. [2015] use forS the cont catenation of the frame at time t and the three that precede, so that the Markovian assumption is reasonable, and use for Q a model dubbed the Deep Q-Network (DQN), composed of two convolutional layers and one fully connected layer with one output value per action, following the classical structure of a LeNet (see § 5.2).

<!-- ZH -->
训练是通过交替播放和记录剧集，并构建小批量 ′ 元组 (s,a,r,s ) ∼ (S,A,R,S ) 在存储的剧集和时间步上采取 n t+1 ，并最小化 N X 1 2 ℒ(w) = (Q(s,a;w)−y ) (6.2)

<!-- EN -->
Training is achieved by alternatively playing and recording episodes, and building mini-batches of ′ tuples (s,a,r,s ) ∼ (S,A,R,S ) taken n t+1 across stored episodes and time steps, and minimizing N X 1 2 ℒ(w) = (Q(s,a;w)−y ) (6.2)

<!-- ZH -->
n N n=1，进行一次 SGD 迭代，其中 y = r 如果此 n 元组是剧集的末尾，否则 y = r + n ′ γmax Q(s,a; wt)。 n 值 帧编号

<!-- EN -->
n N n=1 with one iteration of SGD, where y = r if this n tuple is the end of the episode, and y = r + n ′ γmax Q(s,a; ¯w) otherwise. a n Value Frame number

<!-- ZH -->
图 6.5：该图显示了状态的演变

<!-- EN -->
Figure 6.5: This graph shows the evolution of the state

<!-- ZH -->
valueV (S ) = max Q(S,a)during a game of Breakt a t out.时间点 (1) 和 (2) 处的尖峰对应于清除砖块，在时间点 (3) 处它即将突破顶线，在 (4) 处它确实突破了顶线，这确保了未来的高奖励 [Mnih et al., 2015]。

<!-- EN -->
valueV (S ) = max Q(S,a)during a game of Breakt a t out. The spikes at time points (1) and (2) correspond to clearing a brick, at time point (3) it is about to break through to the top line, and at (4) it does, which ensures a high future reward [Mnih et al., 2015].

<!-- ZH -->
这里 w¯ 是 w 的常量副本，即梯度不会通过它传播到 w。 This is necessary since the target value in Equation 6.1 is the expectation of y, while it is y itself which n is used in Equation 6.2. Fixing w in y results in n a better approximation of the desirable gradient.

<!-- EN -->
Here w¯ is a constant copy of w, i.e. the gradient does not propagate through it to w. This is necessary since the target value in Equation 6.1 is the expectation of y, while it is y itself which n is used in Equation 6.2. Fixing w in y results in n a better approximation of the desirable gradient.

<!-- ZH -->
一个关键问题是用于收集剧集的政策。姆尼赫等人。 [2015] 只需使用 ϵ-贪婪策略，该策略包括以概率 ϵ 完全随机采取行动，否则采用最佳行动 argmax Q(s,a)。为了有利于探索，注入一点随机性是必要的。

<!-- EN -->
A key issue is the policy used to collect episodes. Mnih et al. [2015] simply use the ϵ-greedy strategy, which consists of taking an action completely at random with probability ϵ, and the optimal action argmax Q(s,a) otherwise. Ina jecting a bit of randomness is necessary to favor exploration.

<!-- ZH -->
训练是用一千万帧完成的，相当于不到八天的游戏时间。经过训练的网络可以计算状态值的准确估计（见图 6.5），并且在实验验证中使用的 49 个游戏中的大多数游戏中达到了人类的表现。

<!-- EN -->
Training is done with ten million frames corresponding to a bit less than eight days of gameplay. The trained network computes accurate estimates of the state values (see Figure 6.5), and reaches human performance on a majority of the 49 games used in the experimental validation.
