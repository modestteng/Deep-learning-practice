import torch


# 块说明：统一打印每种张量创建方式的结果，方便初学者对比查看。
def show_tensor(name, tensor):
    print(f"\n{name}")
    print(tensor)
    print(f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}")


# 块说明：演示最常见的张量创建方法，包括直接创建、规则创建和随机创建。
def main():
    # 块说明：根据已有数据直接创建张量，适合把 Python 列表快速转成 Tensor。
    tensor_from_list = torch.tensor([[1, 2, 3], [4, 5, 6]])
    show_tensor("1. torch.tensor() 直接从列表创建", tensor_from_list)

    # 块说明：创建全 0 和全 1 张量，常用于初始化参数或占位。
    zeros_tensor = torch.zeros(2, 3)
    ones_tensor = torch.ones(2, 3)
    show_tensor("2. torch.zeros() 创建全 0 张量", zeros_tensor)
    show_tensor("3. torch.ones() 创建全 1 张量", ones_tensor)

    # 块说明：empty 会分配内存但不做初始化，结果值通常没有实际意义。
    empty_tensor = torch.empty(2, 3)
    show_tensor("4. torch.empty() 创建未初始化张量", empty_tensor)

    # 块说明：arange 和 linspace 常用于生成序列数据。
    arange_tensor = torch.arange(0, 10, 2)
    linspace_tensor = torch.linspace(0, 1, 5)
    show_tensor("5. torch.arange() 创建等差序列", arange_tensor)
    show_tensor("6. torch.linspace() 创建等分序列", linspace_tensor)

    # 块说明：随机张量在初始化权重、构造测试数据时很常见。
    rand_tensor = torch.rand(2, 3)
    randn_tensor = torch.randn(2, 3)
    randint_tensor = torch.randint(0, 10, (2, 3))
    show_tensor("7. torch.rand() 创建 [0, 1) 均匀分布随机数", rand_tensor)
    show_tensor("8. torch.randn() 创建标准正态分布随机数", randn_tensor)
    show_tensor("9. torch.randint() 创建随机整数张量", randint_tensor)

    # 块说明：可以在创建时指定数据类型，便于控制后续计算行为。
    float_tensor = torch.tensor([1, 2, 3], dtype=torch.float32)
    show_tensor("10. 指定 dtype 创建浮点型张量", float_tensor)


# 块说明：脚本入口，直接运行当前文件时执行示例。
if __name__ == "__main__":
    main()
