# 3.3 线性回归的简洁实现（PyTorch版）
import torch
from torch import nn
from torch.utils import data
from d2l import torch as d2l  # d2l库需安装：pip install d2l

# -------------------------------
# 1. 生成数据集
# -------------------------------
true_w = torch.tensor([2, -3.4])
true_b = 4.2
features, labels = d2l.synthetic_data(true_w, true_b, 1000)

# -------------------------------
# 2. 读取数据集
# -------------------------------
def load_array(data_arrays, batch_size, is_train=True):
    """构造一个PyTorch数据迭代器"""
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle=is_train)

batch_size = 10
data_iter = load_array((features, labels), batch_size)

# 测试：打印第一个小批量
X_batch, y_batch = next(iter(data_iter))
print('第一个小批量 X:\n', X_batch)
print('第一个小批量 y:\n', y_batch)

# -------------------------------
# 3. 定义模型
# -------------------------------
net = nn.Sequential(nn.Linear(2, 1))

# -------------------------------
# 4. 初始化模型参数
# -------------------------------
net[0].weight.data.normal_(0, 0.01)
net[0].bias.data.fill_(0)

# -------------------------------
# 5. 定义损失函数
# -------------------------------
loss = nn.MSELoss()

# -------------------------------
# 6. 定义优化算法
# -------------------------------
trainer = torch.optim.SGD(net.parameters(), lr=0.03)

# -------------------------------
# 7. 训练模型
# -------------------------------
num_epochs = 3
for epoch in range(num_epochs):
    for X, y in data_iter:
        l = loss(net(X), y)
        trainer.zero_grad()
        l.backward()
        trainer.step()
    # 每个epoch后计算在全部数据上的loss
    l_epoch = loss(net(features), labels)
    print(f'epoch {epoch + 1}, loss {l_epoch:f}')

# -------------------------------
# 8. 查看训练结果
# -------------------------------
w = net[0].weight.data
b = net[0].bias.data
print('真实w:', true_w, '训练估计误差:', true_w - w.reshape(true_w.shape))
print('真实b:', true_b, '训练估计误差:', true_b - b)
