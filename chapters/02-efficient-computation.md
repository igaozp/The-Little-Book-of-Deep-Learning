# 2 高效计算 / 2 Efficient Computation

<!-- ZH -->
第二章高效计算从实现的角度来看，深度学习是用大量数据执行繁重的计算。图形处理单元 (GPU) 允许在经济实惠的硬件上运行此类计算，从而对该领域的成功发挥了重要作用。

<!-- EN -->
Chapter 2 Efficient Computation From an implementation standpoint, deep learning is about executing heavy computations with large amounts of data. The Graphiical Processing Units (GPUs) have been instrumental in the success of the field by allowing such computations to be run on affordable hardware.

<!-- ZH -->
它们的使用的重要性，以及由此产生的对有效计算的技术限制，迫使该领域的研究不断平衡数学的合理性和新方法的可实施性。

<!-- EN -->
The importance of their use, and the resulting technical constraints on the computations that can be done efficiently, force the research in the field to constantly balance mathematical soundness and implementability of novel methods.

<!-- ZH -->
2.1 GPU、TPU 与批处理

<!-- EN -->
2.1 GPUs, TPUs, and batches

<!-- ZH -->
图形处理单元最初是为实时图像合成而设计的，这需要高度并行的架构，而这种架构恰好非常适合深度模型。随着人工智能用途的增加，GPU 配备了专用的张量核心，并且开发了深度学习专用芯片，例如谷歌的张量处理单元（TPU）。

<!-- EN -->
Graphical Processing Units were originally designed for real-time image synthesis, which requires highly parallel architectures that happen to be well suited for deep models. As their usage for AI has increased, GPUs have been equipped with dedicated tensor cores, and deep-learning specialized chips such as Google’s Tensor Processing Units (TPUs) have been developed.

<!-- ZH -->
GPU 拥有数千个并行单元和自己的快速内存。限制因素通常不是计算单元的数量，而是对内存的读写操作。最慢的链接位于 CPU 内存和 GPU 内存之间，因此应避免跨设备复制数据。此外，GPU本身的结构涉及多级缓存，这些缓存更小但速度更快，并且应该组织计算以避免这些不同缓存之间的复制。

<!-- EN -->
A GPU possesses several thousand parallel units and its own fast memory. The limiting factor is usually not the number of computing units, but the read-write operations to memory. The slowest link is between the CPU memory and the GPU memory, and consequently one should avoid copying data across devices. Moreover, the structure of the GPU itself involves multiple levels of cache memory, which are smaller but faster, and computation should be organized to avoid copies between these different caches.

<!-- ZH -->
具体来说，这是通过将计算组织为完全适合 GPU 内存并并行处理的样本批次来实现的。当操作员组合样本和模型参数时，两者都必须移动到实际计算单元附近的高速缓存中。分批进行仅允许复制模型参数一次，而不是为每个样本复制一次。实际上，GPU 处理适合内存的批次几乎与处理单个样本一样快。

<!-- EN -->
This is achieved, in particular, by organizing the computation in batches of samples that can fit entirely in the GPU memory and are processed in parallel. When an operator combines a sample and model parameters, both have to be moved to the cache memory near the actual computing units. Proceeding by batches allows for copying the model parameters only once, instead of doing it for each sample. In practice, a GPU processes a batch that fits in memory almost as quickly as it would process a single sample.

<!-- ZH -->
标准 GPU 的理论峰值性能为每秒 10 – 10 次浮点运算 (FLOP)，其内存通常为 8 到 80 GB。浮点数的标准 FP32 编码采用 32 位，但经验结果表明，使用 16 位编码，甚至某些操作数更少，不会降低性能。

<!-- EN -->
A standard GPU has a theoretical peak perfor- 13 14 mance of 10 –10 floating-point operations (FLOPs) per second, and its memory typically ranges from 8 to 80 gigabytes. The standard FP32 encoding of float numbers is on 32 bits, but empirical results show that using encoding on 16 bits, or even less for some operands, does not degrade performance.

<!-- ZH -->
我们将在第 3.7 节中回到深度架构的大尺寸。

<!-- EN -->
We will come back in § 3.7 to the large size of deep architectures.

<!-- ZH -->
2.2 张量

<!-- EN -->
2.2 Tensors

<!-- ZH -->
GPU 和深度学习框架（例如 PyTorch 或 JAX）通过将要处理的数量组织为张量来操纵它们，张量是沿多个方向排列的一系列标量。

<!-- EN -->
GPUs and deep learning frameworks such as Py- Torch or JAX manipulate the quantities to be processed by organizing them as tensors, which are series of scalars arranged along several dis- N ×···×N

<!-- ZH -->
1 D

<!-- EN -->
1 D

<!-- ZH -->
混凝土轴。它们是 R 的元素，概括了向量和矩阵的概念。张量用于表示要处理的信号、模型的可训练参数以及它们计算的中间量。后者称为激活，指的是神经元激活。

<!-- EN -->
crete axes. They are elements of R that generalize the notion of vector and matrix. Tensors are used to represent both the signals to be processed, the trainable parameters of the models, and the intermediate quantities they compute. The latter are called activations, in reference to neuronal activations.

<!-- ZH -->
例如，时间序列自然地被编码为 T ×D 张量，或者，由于历史原因，编码为 D×T 张量，其中 T 是其持续时间，D 是每个时间步的特征表示的维度，通常称为通道数。类似地，2D 结构信号可以表示为 D×H ×W 张量，其中 H 和 W 是其高度和宽度。 RGB 图像对应于 D = 3，但在大型模型中通道数可能会增加到数千个。

<!-- EN -->
For instance, a time series is naturally encoded as a T ×D tensor, or, for historical reasons, as a D×T tensor, where T is its duration and D is the dimension of the feature representation at every time step, often referred to as the number of channels. Similarly, a 2D-structured signal can be represented as a D×H ×W tensor, where H and W are its height and width. An RGB image would correspond to D = 3, but the number of channels can grow up to several thousands in large models.

<!-- ZH -->
添加更多维度可以表示一系列对象。 For example, fifty RGB images of resolution 32×24 can be encoded as a 50×3×24×32 tensor. Deep learning libraries provide a large number of operations that encompass standard linear algebra, complex reshaping and extraction, and deep-learning specific operations, some of which we will see in Chapter 4. The implementation of tensors separates the shape representation from the storage layout of the coefficients in memory, which allows many reshaping, transposing, and extraction operations to be done without coefficient copying, hence extremely rapidly.

<!-- EN -->
Adding more dimensions allows for the representation of series of objects. For example, fifty RGB images of resolution 32×24 can be encoded as a 50×3×24×32 tensor. Deep learning libraries provide a large number of operations that encompass standard linear algebra, complex reshaping and extraction, and deep-learning specific operations, some of which we will see in Chapter 4. The implementation of tensors separates the shape representation from the storage layout of the coefficients in memory, which allows many reshaping, transposing, and extraction operations to be done without coefficient copying, hence extremely rapidly.

<!-- ZH -->
在实践中，几乎任何计算都可以分解为基本张量运算，这避免了语言级别的非并行循环和不良的内存管理。 Besides being convenient tools, tensors are instrumental in achieving computational efficiency.所有参与开发可操作深度模型的人员，从驱动程序、库和模型的设计者到计算机和芯片的设计者，都知道数据将作为张量进行操作。 The resulting constraints on locality and block decomposability enable all the actors in this chain to come up with optimal designs.

<!-- EN -->
In practice, virtually any computation can be decomposed into elementary tensor operations, which avoids non-parallel loops at the language level and poor memory management. Besides being convenient tools, tensors are instrumental in achieving computational efficiency. All the people involved in the development of an operational deep model, from the designers of the drivers, libraries, and models to those of the computers and chips, know that the data will be manipulated as tensors. The resulting constraints on locality and block decomposability enable all the actors in this chain to come up with optimal designs.
