from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


# 这一段代码的作用：设置绘图时使用的中文字体，避免图例或标题中的中文出现乱码。
# axes.unicode_minus=False 表示让坐标轴上的负号也能正常显示。
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# 这一段代码的作用：固定随机种子，让每次运行时生成的数据和训练结果更稳定，
# 方便初学者反复运行代码时进行对照学习。
torch.manual_seed(42)


# 这一段代码的作用：构造一份简单的线性回归训练数据。
# 输入：
# sample_count：样本数量。
# 输出：
# x：特征张量，形状是 (样本数, 1)。
# y：标签张量，形状是 (样本数, 1)。
# coef：真实的线性关系参数，格式是 (真实权重, 真实偏置)。
def create_linear_data(sample_count=100):
    # 思想说明：这里先人为设定一条“真实直线”，
    # 然后用它来生成标签数据，这样训练结束后就能比较模型学得准不准。
    true_weight = 2.0
    true_bias = 0.5

    # 这一段代码的作用：随机生成输入特征 x。
    # 形状写成 (sample_count, 1)，表示每个样本只有 1 个特征。
    x = torch.randn(sample_count, 1)

    # 这一段代码的作用：生成少量随机噪声。
    # 加噪声后，数据会更接近真实场景，不会完全落在一条直线上。
    noise = 0.1 * torch.randn(sample_count, 1)

    # 这一段代码的作用：根据线性关系 y = wx + b 生成标签。
    y = true_weight * x + true_bias + noise

    coef = (true_weight, true_bias)
    return x, y, coef


# 这一段代码的作用：把训练用到的关键信息先打印出来，
# 帮助初学者先看清“数据长什么样”，再进入训练流程。
def show_data_info(x, y, coef):
    print("前 5 个特征 x：")
    print(x[:5])
    print()

    print("前 5 个标签 y：")
    print(y[:5])
    print()

    print(f"x 的形状: {tuple(x.shape)}")
    print(f"y 的形状: {tuple(y.shape)}")
    print(f"真实权重和偏置: weight={coef[0]}, bias={coef[1]}")
    print("-" * 50)


# 这一段代码的作用：执行线性回归模型的训练。
# 输入：
# x：训练特征。
# y：训练标签。
# coef：真实参数，用于训练结束后做对比。
# 输出：
# model：训练好的线性层模型。
# loss_list：每一轮训练的平均损失值列表。
def train(x, y, coef):
    # 1. 创建数据集对象，把特征和标签配对保存。
    dataset = TensorDataset(x, y)

    # 2. 创建数据加载器对象。
    # batch_size=16 表示每次取 16 个样本训练。
    # shuffle=True 表示每轮训练前打乱数据顺序。
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # 3. 创建初始的线性回归模型。
    # in_features=1：每个样本只有 1 个输入特征。
    # out_features=1：每个样本只预测 1 个结果。
    model = nn.Linear(in_features=1, out_features=1)

    # 4. 创建损失函数对象。
    # MSELoss 的中文意思是“均方误差损失”，回归问题里非常常见。
    criterion = nn.MSELoss()

    # 5. 创建优化器对象。
    # 这里使用 SGD（随机梯度下降）来更新模型参数。
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # 6. 定义训练过程中需要用到的变量。
    epochs = 100
    loss_list = []

    print("模型刚开始训练时的参数：")
    print(model.state_dict())
    print("-" * 50)

    # 7. 开始按轮次训练。
    for epoch in range(epochs):
        # 这一段代码的作用：每一轮训练开始前，把总损失和总样本数清零。
        total_loss = 0.0
        total_sample = 0

        # 8. 从数据加载器中按批次取数据。
        for batch_index, (train_x, train_y) in enumerate(dataloader):
            # 9. 前向传播：把输入特征送进模型，得到预测值。
            predict_y = model(train_x)

            # 10. 计算当前批次的损失值。
            loss = criterion(predict_y, train_y)

            # 11. 清空上一次计算留下来的梯度。
            optimizer.zero_grad()

            # 12. 反向传播：根据损失值计算每个参数的梯度。
            loss.backward()

            # 13. 更新参数：让权重和偏置朝着损失更小的方向移动。
            optimizer.step()

            # 14. 统计本轮总损失。
            batch_size = train_x.size(0)
            total_loss += loss.item() * batch_size
            total_sample += batch_size

            # 这一段代码的作用：只在第一轮的第一个批次打印一次形状信息，
            # 帮助初学者理解“按批训练”时张量是怎样组织的。
            if epoch == 0 and batch_index == 0:
                print("第一轮第一个批次的张量形状：")
                print(f"train_x 的形状: {tuple(train_x.shape)}")
                print(f"train_y 的形状: {tuple(train_y.shape)}")
                print(f"predict_y 的形状: {tuple(predict_y.shape)}")
                print("-" * 50)

        # 15. 计算这一轮训练的平均损失。
        average_loss = total_loss / total_sample
        loss_list.append(average_loss)
        #参数直接加到这个列表里面，后面打印出来就能看到每一轮的损失值变化情况。

        # 16. 定期打印训练进度，方便观察损失是否在下降。
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"轮数: {epoch + 1:3d}, 平均损失值: {average_loss:.6f}")

    print("-" * 50)
    print(f"{epochs} 轮训练的平均损失分别为：")
    print(loss_list)
    print()

    # 这一段代码的作用：取出训练后学到的参数，并与真实参数做对比。
    learned_weight = model.weight.item()
    learned_bias = model.bias.item()

    print("训练结束后的模型参数：")
    print(model.state_dict())
    print()
    print(f"真实权重: {coef[0]:.4f}, 学到的权重: {learned_weight:.4f}")
    print(f"真实偏置: {coef[1]:.4f}, 学到的偏置: {learned_bias:.4f}")

    return model, loss_list


# 这一段代码的作用：把训练过程中记录下来的损失值画成曲线图。
# 输入：
# loss_list：每一轮训练的平均损失值列表。
# 输出：
# 会在脚本同级目录保存一张损失曲线图片，并弹出图像窗口。
def plot_loss_curve(loss_list):
    # 这一段代码的作用：为横坐标准备轮数数据。
    # 例如第 1 轮、第 2 轮，一直到最后一轮。
    epochs = range(1, len(loss_list) + 1)

    # 这一段代码的作用：创建画布，并把损失值随轮数变化的曲线画出来。
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss_list, marker="o", linewidth=2)

    # 这一段代码的作用：补充标题、坐标轴名称和网格线，
    # 让初学者更容易看清楚“损失是在怎么变化”。
    plt.title("Linear Regression Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    # 这一段代码的作用：把图片保存到脚本所在目录，方便训练后直接查看结果文件。
    save_path = Path(__file__).with_name("linear_regression_loss_curve.png")
    plt.savefig(save_path, dpi=200)
    print(f"损失曲线图片已保存到: {save_path}")

    # 这一段代码的作用：根据当前绘图后端决定是否弹出图像窗口。
    # 如果当前环境没有图形界面，就只保存图片，不强行显示窗口。
    backend_name = plt.get_backend().lower()
    if "agg" in backend_name:
        print("当前环境不支持弹出图像窗口，请直接查看保存下来的图片文件。")
    else:
        plt.show()

    # 这一段代码的作用：关闭当前图像，避免重复运行脚本时占用多余资源。
    plt.close()


# 这一段代码的作用：绘制样本点、模型预测直线和真实直线，
# 帮助初学者直观看到“模型学到的结果”和“真实规律”是否接近。
# 输入：
# x：原始特征张量，形状是 (样本数, 1)。
# y：原始标签张量，形状是 (样本数, 1)。
# model：训练好的模型。
# coef：真实参数，格式是 (真实权重, 真实偏置)。
# 输出：
# 会在脚本同级目录保存一张预测值和真实值的对比图，并在支持图形界面的环境中显示图像。
def plot_prediction_comparison(x, y, model, coef):
    # 这一段代码的作用：先把二维张量压平成一维，再按 x 从小到大排序。
    # 这样画出来的折线会更平滑，不会因为 x 的顺序被打乱而出现来回折返的情况。
    flat_x = x.view(-1)
    flat_y = y.view(-1)
    sorted_x, sorted_indices = torch.sort(flat_x)
    sorted_y = flat_y[sorted_indices]

    # 思想说明：散点图适合展示带噪声的原始样本，
    # 直线图适合展示模型预测规律和真实线性规律。
    plt.figure(figsize=(8, 5))

    # 这一段代码的作用：绘制原始样本点分布。
    plt.scatter(
        sorted_x.detach().cpu().numpy(),
        sorted_y.detach().cpu().numpy(),
        color="steelblue",
        alpha=0.7,
        label="样本点",
    )

    # 这一段代码的作用：让训练好的模型对排序后的 x 做预测，
    # 得到一条可以直接画出来的“模型预测直线”。
    with torch.no_grad():
        sorted_x_for_model = sorted_x.unsqueeze(1)
        predict_y = model(sorted_x_for_model).view(-1)

    # 这一段代码的作用：根据真实权重和真实偏置，计算真实直线上的 y 值。
    true_y = coef[0] * sorted_x + coef[1]

    # 这一段代码的作用：把模型预测值和真实值分别画成两条线，方便对比。
    plt.plot(
        sorted_x.detach().cpu().numpy(),
        predict_y.detach().cpu().numpy(),
        color="red",
        linewidth=2,
        label="预测值",
    )
    plt.plot(
        sorted_x.detach().cpu().numpy(),
        true_y.detach().cpu().numpy(),
        color="green",
        linewidth=2,
        linestyle="--",
        label="真实值",
    )

    # 这一段代码的作用：补充标题、坐标轴名称、图例和网格，让图像更容易读懂。
    plt.title("Prediction vs Ground Truth")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    # 这一段代码的作用：把预测对比图保存到脚本所在目录。
    save_path = Path(__file__).with_name("linear_regression_prediction_comparison.png")
    plt.savefig(save_path, dpi=200)
    print(f"预测值和真实值对比图已保存到: {save_path}")

    # 这一段代码的作用：根据当前绘图后端决定是否弹出图像窗口。
    # 如果当前环境没有图形界面，就只保存图片，不强行显示窗口。
    backend_name = plt.get_backend().lower()
    if "agg" in backend_name:
        print("当前环境不支持弹出图像窗口，请直接查看保存下来的图片文件。")
    else:
        plt.show()

    # 这一段代码的作用：关闭当前图像，避免重复运行脚本时占用多余资源。
    plt.close()


# 这一段代码的作用：用训练好的模型做一次简单预测，
# 让初学者看到“模型训练完之后可以拿来做什么”。
def test_model(model):
    # 这一段代码的作用：手动准备一个待预测的输入值。
    test_x = torch.tensor([[3.0]])

    # 这一段代码的作用：关闭梯度计算，只做预测，不做训练。
    with torch.no_grad():
        predict_y = model(test_x)

    print("-" * 50)
    print(f"测试输入 x = {test_x.item():.1f}")
    print(f"模型预测值 y = {predict_y.item():.4f}")


# 这一段代码的作用：组织整个程序的执行流程。
def main():
    # 1. 生成训练数据。
    x, y, coef = create_linear_data(sample_count=100)

    # 2. 打印数据基本信息。
    show_data_info(x, y, coef)

    # 3. 训练模型。
    model, loss_list = train(x, y, coef)

    # 4. 测试模型预测效果。
    test_model(model)

    # 5. 绘制并保存预测值和真实值的对比图。
    plot_prediction_comparison(x, y, model, coef)

    # 6. 绘制并保存损失曲线图。
    plot_loss_curve(loss_list)


# 这一段代码的作用：作为脚本入口。
if __name__ == "__main__":
    main()
#真是精彩
