import torch
from torch import nn, optim


# 这一段代码的作用：固定随机种子，让每次运行脚本时得到的初始参数和训练结果更稳定，
# 这样更方便初学者反复运行和对照学习。
torch.manual_seed(42)


# 这一段代码的作用：演示 CrossEntropyLoss 最基础的使用方法。
# 输入：
# logits：模型直接输出的分数，形状是 (批量大小, 类别数)
# labels：每个样本对应的真实类别编号，形状是 (批量大小,)
# 输出：
# 返回计算得到的交叉熵损失值
def show_basic_cross_entropy_example():
    print("=" * 60)
    print("一、CrossEntropyLoss 的基础用法")
    print("=" * 60)

    # 这一段代码的作用：手动准备 4 个样本的“模型输出分数”。
    # 每一行表示 1 个样本，每一列表示 1 个类别。
    # 这里一共有 3 个类别，所以每行有 3 个分数。
    logits = torch.tensor(
        [
            [2.5, 0.3, -1.2],
            [0.1, 1.8, 0.5],
            [-0.3, 0.2, 2.4],
            [1.2, 2.0, 0.1],
        ],
        dtype=torch.float32,
    )

    # 这一段代码的作用：准备每个样本的真实类别编号。
    # 要特别注意：CrossEntropyLoss 默认要的不是 one-hot 编码，
    # 而是类别下标，例如 0、1、2。
    labels = torch.tensor([0, 1, 2, 1], dtype=torch.long)

    # 这一段代码的作用：创建交叉熵损失函数对象。
    criterion = nn.CrossEntropyLoss()

    # 这一段代码的作用：直接把 logits 和 labels 交给损失函数计算损失。
    # 要特别注意：这里传入的是原始分数 logits，不需要自己先做 softmax。
    loss = criterion(logits, labels)

    # 这一段代码的作用：把 logits 转成概率，方便观察每个样本更偏向哪个类别。
    # 注意：这一步只是为了展示结果，不是给 CrossEntropyLoss 用的。
    probabilities = torch.softmax(logits, dim=1)

    # 这一段代码的作用：找出每个样本分数最高的类别，作为当前预测结果。
    predicted_classes = torch.argmax(logits, dim=1)

    print(f"logits 的形状: {tuple(logits.shape)}")
    print(logits)
    print()

    print(f"labels 的形状: {tuple(labels.shape)}")
    print(labels)
    print()

    print("softmax 后的类别概率：")
    print(probabilities)
    print()

    print("当前预测类别：")
    print(predicted_classes)
    print()

    print(f"交叉熵损失值: {loss.item():.6f}")
    print()

    # 这一段代码的作用：用更直白的话总结 CrossEntropyLoss 最常见的使用规则。
    print("使用要点：")
    print("1. 输入应该是模型的原始输出 logits，不要提前做 softmax。")
    print("2. 标签应该是类别编号，不是 one-hot 编码。")
    print("3. logits 的形状通常是 (batch_size, num_classes)。")
    print("4. labels 的形状通常是 (batch_size,)。")
    print()

    return loss


# 这一段代码的作用：构造一个很小的三分类数据集，方便演示交叉熵损失在训练中的使用。
# 输出：
# features：输入特征张量，形状是 (样本数, 2)
# labels：类别标签张量，形状是 (样本数,)
def create_toy_classification_data():
    # 思想说明：这里故意把三类样本分布在平面中的三个不同区域，
    # 这样线性分类器比较容易学到“不同区域对应不同类别”的规律。
    features = torch.tensor(
        [
            [2.0, 1.0],
            [1.8, 1.3],
            [2.2, 0.8],
            [1.5, 1.7],
            [-2.0, -1.0],
            [-1.8, -1.4],
            [-2.2, -0.7],
            [-1.5, -1.8],
            [0.0, 2.5],
            [0.3, 2.2],
            [-0.2, 2.8],
            [0.4, 1.9],
        ],
        dtype=torch.float32,
    )

    labels = torch.tensor(
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
        dtype=torch.long,
    )

    return features, labels


# 这一段代码的作用：打印数据集的基础信息，帮助初学者先理解“输入长什么样，标签长什么样”。
def show_dataset_info(features, labels):
    print("=" * 60)
    print("二、一个简单的三分类训练示例")
    print("=" * 60)

    print(f"features 的形状: {tuple(features.shape)}")
    print(features)
    print()

    print(f"labels 的形状: {tuple(labels.shape)}")
    print(labels)
    print()


# 这一段代码的作用：使用线性层 + CrossEntropyLoss 训练一个最简单的三分类模型。
# 输入：
# features：输入特征
# labels：真实类别编号
# 输出：
# model：训练后的分类模型
# loss_history：每轮训练的损失值列表
def train_simple_classifier(features, labels):
    # 这一段代码的作用：创建一个最简单的线性分类模型。
    # in_features=2 表示每个样本有 2 个输入特征。
    # out_features=3 表示模型要输出 3 个类别的分数。
    model = nn.Linear(in_features=2, out_features=3)

    # 这一段代码的作用：创建交叉熵损失函数。
    criterion = nn.CrossEntropyLoss()

    # 这一段代码的作用：创建优化器，使用 SGD 来更新模型参数。
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    epochs = 100
    loss_history = []

    print("模型刚开始训练时的参数：")
    print(model.state_dict())
    print()

    # 这一段代码的作用：执行完整的训练循环。
    for epoch in range(epochs):
        # 这一段代码的作用：前向传播，得到每个样本对每个类别的原始分数。
        logits = model(features)

        # 这一段代码的作用：计算当前模型输出和真实标签之间的交叉熵损失。
        loss = criterion(logits, labels)

        # 这一段代码的作用：先清空上一轮留下的梯度，避免梯度累加。
        optimizer.zero_grad()

        # 这一段代码的作用：根据损失值反向传播，计算每个参数的梯度。
        loss.backward()

        # 这一段代码的作用：使用优化器根据梯度更新参数。
        optimizer.step()

        loss_history.append(loss.item())

        # 这一段代码的作用：在第一轮训练时，打印关键张量的形状，
        # 帮助初学者建立“输入 -> 模型输出 -> 损失函数”的对应关系。
        if epoch == 0:
            print("第一轮训练时的关键张量形状：")
            print(f"features 的形状: {tuple(features.shape)}")
            print(f"logits 的形状: {tuple(logits.shape)}")
            print(f"labels 的形状: {tuple(labels.shape)}")
            print()

        # 这一段代码的作用：定期输出训练进度，观察损失是否在下降。
        if epoch == 0 or (epoch + 1) % 20 == 0:
            print(f"第 {epoch + 1:3d} 轮，损失值: {loss.item():.6f}")

    print()
    print("模型训练结束后的参数：")
    print(model.state_dict())
    print()

    return model, loss_history


# 这一段代码的作用：用训练好的模型做预测，并把结果打印出来。
# 输入：
# model：训练完成的分类模型
# features：输入特征
# labels：真实标签
def show_prediction_results(model, features, labels):
    # 这一段代码的作用：关闭梯度计算，只做推理和结果展示。
    with torch.no_grad():
        logits = model(features)
        probabilities = torch.softmax(logits, dim=1)
        predicted_classes = torch.argmax(logits, dim=1)

    # 这一段代码的作用：计算分类准确率，方便直观看训练效果。
    accuracy = (predicted_classes == labels).float().mean().item()

    print("训练完成后的预测结果：")
    print("每一行分别表示：[类别0概率, 类别1概率, 类别2概率]")
    print(probabilities)
    print()

    print("模型预测类别：")
    print(predicted_classes)
    print()

    print("真实类别：")
    print(labels)
    print()

    print(f"分类准确率: {accuracy * 100:.2f}%")


# 这一段代码的作用：组织整个脚本的执行流程。
def main():
    show_basic_cross_entropy_example()

    features, labels = create_toy_classification_data()
    show_dataset_info(features, labels)

    model, _ = train_simple_classifier(features, labels)
    show_prediction_results(model, features, labels)


# 这一段代码的作用：把当前文件作为脚本直接运行时，自动执行主流程。
if __name__ == "__main__":
    main()
