![image-20260308163045092](../../AppData/Roaming/Typora/typora-user-images/image-20260308163045092.png)

为什么浅层的神经元要比这个深层神经元要多，真是和残差神经网络联系起来了，为了提取更多的特征，不要让特征在前面丢失

![image-20260308164235622](../../AppData/Roaming/Typora/typora-user-images/image-20260308164235622.png)

他这个NLP中的序列数据和数电中的时序逻辑电路，都强调的是这个相互之间的依赖性。序和时间有关，是这个意思。

![image-20260309204004085](../../AppData/Roaming/Typora/typora-user-images/image-20260309204004085.png)

两种方式去创建这个tensor数据类型

大写可以随机生成这个张量，可以指定生成张量维度

张量数据类型是需要我们自己通过函数进行转换的，将这个列表转换为这个张量数据类型

![image-20260309210224838](../../AppData/Roaming/Typora/typora-user-images/image-20260309210224838.png)

我觉得这个zero_like方法的使用是为了后面，将任意类型的数据类型转换为这个全0或1的张量

![image-20260309210439587](../../AppData/Roaming/Typora/typora-user-images/image-20260309210439587.png)

好一个full指定，255指定

![image-20260309211555910](../../AppData/Roaming/Typora/typora-user-images/image-20260309211555910.png)

有意思，固定随机种子，和这个时间戳随机种子，对后面的随机数用处很大

![image-20260309214158416](../../AppData/Roaming/Typora/typora-user-images/image-20260309214158416.png)

直接张量进行点，这是张量类的方法，或者说是一个成员方法

![image-20260309215426056](../../AppData/Roaming/Typora/typora-user-images/image-20260309215426056.png)

自动微分算出这个导数，反向调整这个参数，比如这个自动微分的值为负数，那么参数增加，单调递减，loss降低

浅拷贝共享内存，深拷贝不共享内存

![image-20260309223136059](../../AppData/Roaming/Typora/typora-user-images/image-20260309223136059.png)

dot函数是用来做矩阵点乘的



![image-20260311142030375](../../AppData/Roaming/Typora/typora-user-images/image-20260311142030375.png)

所谓对这个张量的运算，都是对这个行和列的运算，还有的就是这个对这个整体的运算

![image-20260311144006679](../../AppData/Roaming/Typora/typora-user-images/image-20260311144006679.png)

当事人怎么想的，这么这样去进行匹配，但是也感觉到有点合理，似乎更能工程化一些

![image-20260311144239280](../../AppData/Roaming/Typora/typora-user-images/image-20260311144239280.png)

整体思想，直接嵌套，真是精彩，，但是奇葩的是，它竟然是这个前面的进行这个整体匹配

![image-20260311144654942](../../AppData/Roaming/Typora/typora-user-images/image-20260311144654942.png)



放前，放后，去掉前行，拿去前行

![image-20260311144914504](../../AppData/Roaming/Typora/typora-user-images/image-20260311144914504.png)

它这里面的这个步长挺有意思的

![image-20260311150156076](../../AppData/Roaming/Typora/typora-user-images/image-20260311150156076.png)

0轴相当于是三维坐标扩展轴，一个点其实是一个二维图表

![image-20260311151414359](../../AppData/Roaming/Typora/typora-user-images/image-20260311151414359.png)

原来如此，我真是傻了，原来他的这个轴和位置是一一对应的‘

![image-20260311164336577](../../AppData/Roaming/Typora/typora-user-images/image-20260311164336577.png)

他这个三维张量的理解还是非常有意思的

![image-20260311164620558](../../AppData/Roaming/Typora/typora-user-images/image-20260311164620558.png)

他这里的0维一维，没想到就是指的是这个第一个位置，这点真是有肆意

![image-20260311165230644](../../AppData/Roaming/Typora/typora-user-images/image-20260311165230644.png)

好一个线性内存中的数据，难怪是这个一行一行数的，一行数完，数另一行

![image-20260311171125277](../../AppData/Roaming/Typora/typora-user-images/image-20260311171125277.png)

premute可以大改，transpose只能进行这个小改

![image-20260311171249739](../../AppData/Roaming/Typora/typora-user-images/image-20260311171249739.png)

存储数据和逻辑存储的一致性，这是数据结构的内容

![image-20260311171519529](../../AppData/Roaming/Typora/typora-user-images/image-20260311171519529.png)

连续还是不连续，取决于这个物理和逻辑上的一致性

![image-20260311191321155](../../AppData/Roaming/Typora/typora-user-images/image-20260311191321155.png)

你可以理解为两者的负相关的特性

![image-20260311191511139](../../AppData/Roaming/Typora/typora-user-images/image-20260311191511139.png)

原来是sqrt，平方的意思

![image-20260311192031371](../../AppData/Roaming/Typora/typora-user-images/image-20260311192031371.png)

我怎么感觉这和我以前的东西都串起来了

![image-20260311192953691](../../AppData/Roaming/Typora/typora-user-images/image-20260311192953691.png)

竟然将这个张量的数据类型tensor中的grad属性取出来，并且这个数据类型被认为是这个一个类，是一种什么样的类呢，在这里来看，是一个可以反向传播的类，真是奇特，属性变成了反向传播的类

![image-20260311193409919](../../AppData/Roaming/Typora/typora-user-images/image-20260311193409919.png)

好一个张量，他这里的这个loss是一个张量，需要转换为标量才能进行求导

![image-20260311193909800](../../AppData/Roaming/Typora/typora-user-images/image-20260311193909800.png)

这一点竟然和前面的矩阵乘法，矩阵幂次方联系起来了

![image-20260311200941903](../../AppData/Roaming/Typora/typora-user-images/image-20260311200941903.png)

所以这个损失函数应当是各个权重所构成的高维空间，我们求解这个损失函数的导数，求解的应当是这个能够使损失函数降低的流动方向的权重更新

![image-20260311201240964](../../AppData/Roaming/Typora/typora-user-images/image-20260311201240964.png)

好一个梯度是这个能够使这个损失函数上升最快的方向，所以我们权重变化量应当与其成负相关，真是精彩

![image-20260311201506290](../../AppData/Roaming/Typora/typora-user-images/image-20260311201506290.png)

所以你在这里面才能直接使用这个backward而可以不使用这个sum，就在于他是标量，单维空间，全微分和求导结果一样

![image-20260311201733853](../../AppData/Roaming/Typora/typora-user-images/image-20260311201733853.png)

不是，而是梯度值会记录到这个w的grad参数里面，而不是直接更新了这个w，条件不够，儿这个梯度值确是足够的

他只是计算出来了这个梯度，而对于这个具体更新的幅度大小，我们是要自己通过学习率进行设计的

![image-20260311202256273](../../AppData/Roaming/Typora/typora-user-images/image-20260311202256273.png)

真是越来越清晰了，为什么要清空这个梯度，因为他的这个每次的反向传播都会将这个梯度进行累加，所以要zero

![image-20260311203157196](../../AppData/Roaming/Typora/typora-user-images/image-20260311203157196.png)

梯度没有的时候，第一次，还不能够进行这个清零

![image-20260311203704064](../../AppData/Roaming/Typora/typora-user-images/image-20260311203704064.png)

反向传播的过程就是自动求导的过程，这个求解的导数值会自动记录到这个权重w里面，然后去使用这个记录的参数，或者说成员变量去通过公式自动更新这个变量值

![image-20260311205508131](../../AppData/Roaming/Typora/typora-user-images/image-20260311205508131.png)

我们使用这个detach方法的目的就是为了得到这个张量，这个干净的张量，没有这个求导记录的张量，为什么要这样的张量，是为了后面的方便计算，进行其他的比如numpy计算的时候必须要这个干净的张量

![image-20260311210920131](../../AppData/Roaming/Typora/typora-user-images/image-20260311210920131.png)

这个函数本质是正太分布随机取值

![image-20260311211551039](../../AppData/Roaming/Typora/typora-user-images/image-20260311211551039.png)

确实是给每一行都加上一个偏置，真是有意思，是将这个张量整体放上去

![image-20260311212120323](../../AppData/Roaming/Typora/typora-user-images/image-20260311212120323.png)

果然是每一个权重分量都有一个梯度值，这样求解的才是这个合理的情况，求解的才是这个全微分的结果

![image-20260311212348207](../../AppData/Roaming/Typora/typora-user-images/image-20260311212348207.png)

确实，每一次都是这个公式，我们在这里直接将这个公式进行打包成这个优化器了

![image-20260311212737896](../../AppData/Roaming/Typora/typora-user-images/image-20260311212737896.png)

数据加载器是为了，分批次取出数据

真是越来越清晰了

![image-20260311220751683](../../AppData/Roaming/Typora/typora-user-images/image-20260311220751683.png)

你可以将这个x理解为贝叶斯函数中的已知条件就是|后部分

![image-20260311221426033](../../AppData/Roaming/Typora/typora-user-images/image-20260311221426033.png)

好一个解包，好一个一个一个传出去，只有这样我们才能在之后进行这个batchsize，批量训练

![image-20260311221956511](../../AppData/Roaming/Typora/typora-user-images/image-20260311221956511.png)

其实并不奇怪，你在奇特于为什么他可以帮助我们进行这个创建，因为训练过程原本就是随机的，在此基础上，他随机给值，然后将这个参数训练出来即可，一切都通了，但是在后面的具身智能的学习中，他还会使用这个已有的参数，冻结的参数，不过，这都是进阶部分了

![image-20260311222622581](../../AppData/Roaming/Typora/typora-user-images/image-20260311222622581.png)

这个resahpe真是有意思，自动帮你计算这个是多少，多行一列

![image-20260312103300050](../../AppData/Roaming/Typora/typora-user-images/image-20260312103300050.png)

确实是样本数加这个输入特征数，你从这个构建的过程就可以看出来

![image-20260312105332202](../../AppData/Roaming/Typora/typora-user-images/image-20260312105332202.png)

w，y和这个L，三者是构成了这个链式求导法则的基础

![image-20260312110214462](../../AppData/Roaming/Typora/typora-user-images/image-20260312110214462.png)

其实没什么特别的地方，就是对这个损失函数进行求解对w的导数，确实结果是全微分，但是我们要的只是根据这轮训练的这个样本的(yi−yigt)xi，这些东西都是可以直接得到的，计算出来实际的梯度值，然后用来更新即可，这个是一维度特征和输出，如果是多维度输出呢

那么对于每一个数据

原来如此，我们是对这个权重进行求导，也就是权重的参数的数量决定了我们是否进行这个全微分，而对于批量，并没有这个全微分的特点，而仅仅只是这个数据的相加

![image-20260312111123806](../../AppData/Roaming/Typora/typora-user-images/image-20260312111123806.png)

原来如此，当输出输入这个维度是高维的时候才会有这个全微分，而对于仅仅的损失函数仅仅只是

多批次训练只是让这个训练更加的稳定，多个数据共同更新一次参数这个就是本质，真是精彩

![image-20260312163400529](../../AppData/Roaming/Typora/typora-user-images/image-20260312163400529.png)

有意思，关于批量的参数，第一批的编号是多少，第二批，等等

![image-20260312163702847](../../AppData/Roaming/Typora/typora-user-images/image-20260312163702847.png)

原来如此，这是一个按照轮数记录的损失

![image-20260312164219399](../../AppData/Roaming/Typora/typora-user-images/image-20260312164219399.png)

副驾驶真是好名字

![image-20260313152111938](../../AppData/Roaming/Typora/typora-user-images/image-20260313152111938.png)

有意思，对每一个像素作为一个feature

![image-20260314222909433](../../AppData/Roaming/Typora/typora-user-images/image-20260314222909433.png)

好一个涌现的能力

![image-20260314223216831](../../AppData/Roaming/Typora/typora-user-images/image-20260314223216831.png)

真是精彩至极啊

![image-20260314224022104](../../AppData/Roaming/Typora/typora-user-images/image-20260314224022104.png)

偏置，让这个线性函数的能力变强了

![image-20260314224106636](../../AppData/Roaming/Typora/typora-user-images/image-20260314224106636.png)

算出结果之后还会家加上这一层的偏置向量

![image-20260314224757057](../../AppData/Roaming/Typora/typora-user-images/image-20260314224757057.png)

真是夸张，炼丹名不传虚，可以可以

![image-20260314224843356](../../AppData/Roaming/Typora/typora-user-images/image-20260314224843356.png)

这就是前面层的神经元个数多，后面少的原因吗

![image-20260314224958558](../../AppData/Roaming/Typora/typora-user-images/image-20260314224958558.png)

在这种情况下，我们可以将这个模型抽象为人，他自身进化出来的能力

![image-20260314231348830](../../AppData/Roaming/Typora/typora-user-images/image-20260314231348830.png)

确实，这个梯度很小的时候，这个优化器更新不动

![image-20260314231513743](../../AppData/Roaming/Typora/typora-user-images/image-20260314231513743.png)

怎么感觉人像是被设计出来的

![image-20260314231743633](../../AppData/Roaming/Typora/typora-user-images/image-20260314231743633.png)

和高中的东西联系起来了

![image-20260314232048156](../../AppData/Roaming/Typora/typora-user-images/image-20260314232048156.png)

确实，对于每一层神经元，他的这个偏置的列数都是无关紧要的

![image-20260314232604570](../../AppData/Roaming/Typora/typora-user-images/image-20260314232604570.png)

好一个wx，真是精彩，w乘上这个x，真是太符合计算直觉了

每一个神经元对应着一个线性函数，线性函数求玩这个值之后，使用这个激活函数

![image-20260314233048738](../../AppData/Roaming/Typora/typora-user-images/image-20260314233048738.png)

函数的叠加复合出结果，通过链式求导法则的反向传播的权重平摊

![image-20260314233235076](../../AppData/Roaming/Typora/typora-user-images/image-20260314233235076.png)

这个梯度流动，高维空间的流动，根据这个流动去更新这个各个参数

![image-20260314234421409](../../AppData/Roaming/Typora/typora-user-images/image-20260314234421409.png)

好一个表达能力没有涌现

![image-20260314235252399](../../AppData/Roaming/Typora/typora-user-images/image-20260314235252399.png)

结果竟然通过变化到达了这个一层神经元就可以拟合的结果

![image-20260315105910545](../../AppData/Roaming/Typora/typora-user-images/image-20260315105910545.png)

确实从这个导数图像来看，这个梯度最终丢失了

![image-20260315110442697](../../AppData/Roaming/Typora/typora-user-images/image-20260315110442697.png)

反向传播阶段，链式求导法则的五次叠加，即便每一次这个导数都是最大值0.25，在最后更新第一层的时候，这个梯度也会直接消失

![image-20260315111550205](../../AppData/Roaming/Typora/typora-user-images/image-20260315111550205.png)

深层造成的梯度消失的问题，层数的逐渐加深，和这个链式求导的不断的迭代，导致的这个梯度消失的问题

![image-20260315112029201](../../AppData/Roaming/Typora/typora-user-images/image-20260315112029201.png)

是由于这个f（x）的值始终是这个0的特点，导致的这个，梯度始终为1的结果，由此而导致的梯度的不会丢失的现象

![image-20260315112718095](../../AppData/Roaming/Typora/typora-user-images/image-20260315112718095.png)

他是构造了一个向量大概是1000维度，点，由这些点最终绘出这个图像

![image-20260315150059421](../../AppData/Roaming/Typora/typora-user-images/image-20260315150059421.png)

第一次或者前几次的反向传播是和你初始设置的这个值是息息相关的

![image-20260315152121764](../../AppData/Roaming/Typora/typora-user-images/image-20260315152121764.png)

补偿reul这种初始化，防止数据丢掉过多

![image-20260315153631531](../../AppData/Roaming/Typora/typora-user-images/image-20260315153631531.png)

他这好像意思是加权求和的数量的问题，如果数量多，那初始权重就设置少一点

![image-20260315154436678](../../AppData/Roaming/Typora/typora-user-images/image-20260315154436678.png)

凯明初始化只考虑这个前面的输入层，而这个xavier初始化就不仅仅考虑这个前层，也考虑这个厚层

![image-20260315154657452](../../AppData/Roaming/Typora/typora-user-images/image-20260315154657452.png)

即便是均匀分布初始化，也是有这个分之一的特点，就是为了这个防止这个梯度爆炸

需要交朋友，但是也不能太执着，太过于渴望，抓住机会去交朋友，这样的机会以后会有很多，不急于一时去交很多的朋友，专注于学习更加重要

![image-20260315173151139](../../AppData/Roaming/Typora/typora-user-images/image-20260315173151139.png)

竟然是直接构造出来一个5行三列的结果

![image-20260315173447857](../../AppData/Roaming/Typora/typora-user-images/image-20260315173447857.png)

好一个线性回归没有这个隐藏层

![image-20260315174207347](../../AppData/Roaming/Typora/typora-user-images/image-20260315174207347.png)

直接对这个线性层进行凯明初始化，真是很精彩

![image-20260315175521737](../../AppData/Roaming/Typora/typora-user-images/image-20260315175521737.png)

而我要完成的就是这四个步骤的反复学习与训练

![image-20260315175719887](../../AppData/Roaming/Typora/typora-user-images/image-20260315175719887.png)

这个参数总量就是我们所说的这个7b，一样的东西

![image-20260315180156878](../../AppData/Roaming/Typora/typora-user-images/image-20260315180156878.png)

原来是这个样子进行对应的

这个隐藏层在此基础上，我们应该用另一种理解的方法，应当是两者中间的部分，夹在中间的部分

![image-20260315180955799](../../AppData/Roaming/Typora/typora-user-images/image-20260315180955799.png)

有意思，真是精彩，这个加权求和竟然是通过这个liners1函数进行完成的

第一次先定义神经网络并初始化，后面进行前向传播阶段的时候才有这个进行加权求和和这个激活函数的操作，而这些东西构成了这个

![image-20260315181915665](../../AppData/Roaming/Typora/typora-user-images/image-20260315181915665.png)

softmax确实应该进行这个按行计算，毕竟这每一行，对应的恰好是几个类别，但是还有特别的是，多行呢，你怎么理解，抽象的高维空间，类别的写法

![image-20260315182144158](../../AppData/Roaming/Typora/typora-user-images/image-20260315182144158.png)

这里面都是调用这个方法然后进行完成的

# 构建，训练测试，这三个是不同的板块，同等级的

![image-20260315195903764](../../AppData/Roaming/Typora/typora-user-images/image-20260315195903764.png)

这个维度的扩展带来的这个样本和特征的新的理解

![image-20260315201616411](../../AppData/Roaming/Typora/typora-user-images/image-20260315201616411.png)

模型结构搭建好，在你前向传播的时候就会自动进行这个调用

![image-20260315201735554](../../AppData/Roaming/Typora/typora-user-images/image-20260315201735554.png)

每一个样本都会输出一个置信度结果



![image-20260315205713683](../../AppData/Roaming/Typora/typora-user-images/image-20260315205713683.png)

好一个交叉熵损失，真实的概率乘上这个实际的概率，这个本质是预测成功的概率，与损失函数相违背，那么加上一个负号就变成了这个，失败的概率，至少从这个增长方向上，越小越好，这就是函数单调性的变化

![image-20260315210411683](../../AppData/Roaming/Typora/typora-user-images/image-20260315210411683.png)

原来如此，如果你使用这个多分类交叉熵，那么他的这个底层自动包含这个softmax损失函数

二分类损失函数就是看你对自己所做出的这个预测够不够自信，或者说你预测的够不够准确，有两个类别的准确，0和1的准确





那这个二分类是不是说，非batch的二分类，是不是说他的这个每一个维度都代表着这一个，独立的类别，比如是鸟和不是鸟，是乌龟和不是乌龟，而交叉熵损失是一行代表一条数据预测，是这几种物品的预测概率

![image-20260315214026841](../../AppData/Roaming/Typora/typora-user-images/image-20260315214026841.png)

在此基础上，所以这个二分类无需和为1，多分类则必须和为1

![image-20260315214127799](../../AppData/Roaming/Typora/typora-user-images/image-20260315214127799.png)

这个解释的不错





