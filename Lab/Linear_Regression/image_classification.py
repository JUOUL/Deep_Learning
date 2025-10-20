# 3.5 图像分类数据集（Fashion-MNIST）
import torch
from torch.utils import data
import torchvision
from torchvision import transforms
from d2l import torch as d2l  # d2l库需安装：pip install d2l
import matplotlib.pyplot as plt

# -------------------------------------
# 1. 设置显示方式
# -------------------------------------
d2l.use_svg_display()  # Notebook可显示矢量图
# 如果在脚本中使用：
# plt.ion()  # 可交互显示

# -------------------------------------
# 2. 下载并读取Fashion-MNIST数据集
# -------------------------------------
trans = transforms.ToTensor()
mnist_train = torchvision.datasets.FashionMNIST(
    root="../data", train=True, transform=trans, download=True)
mnist_test = torchvision.datasets.FashionMNIST(
    root="../data", train=False, transform=trans, download=True)

print("训练集样本数:", len(mnist_train))
print("测试集样本数:", len(mnist_test))
print("第一个训练样本形状:", mnist_train[0][0].shape)  # torch.Size([1,28,28])

# -------------------------------------
# 3. 标签索引转文本
# -------------------------------------
def get_fashion_mnist_labels(labels):
    """返回Fashion-MNIST数据集的文本标签"""
    text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [text_labels[int(i)] for i in labels]

# -------------------------------------
# 4. 可视化函数
# -------------------------------------
def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5):
    """绘制图像列表"""
    figsize = (num_cols * scale, num_rows * scale)
    _, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    axes = axes.flatten()
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        if torch.is_tensor(img):
            ax.imshow(img.squeeze().numpy(), cmap='gray')
        else:
            ax.imshow(img)
        ax.axes.get_xaxis().set_visible(False)
        ax.axes.get_yaxis().set_visible(False)
        if titles:
            ax.set_title(titles[i])
    plt.show()
    return axes

# 测试：显示训练集前18个样本
X, y = next(iter(data.DataLoader(mnist_train, batch_size=18)))
show_images(X.reshape(18, 28, 28), 2, 9, titles=get_fashion_mnist_labels(y))

# -------------------------------------
# 5. 小批量数据读取
# -------------------------------------
batch_size = 256

def get_dataloader_workers():
    """使用4个进程来读取数据"""
    return 4

train_iter = data.DataLoader(mnist_train, batch_size, shuffle=True,
                             num_workers=get_dataloader_workers())
test_iter = data.DataLoader(mnist_test, batch_size, shuffle=False,
                            num_workers=get_dataloader_workers())

# -------------------------------------
# 6. 测试读取速度
# -------------------------------------
timer = d2l.Timer()
for X, y in train_iter:
    continue
print(f'读取训练集所需时间: {timer.stop():.2f} sec')

# -------------------------------------
# 7. 封装函数：读取Fashion-MNIST数据集
# -------------------------------------
def load_data_fashion_mnist(batch_size, resize=None):
    """下载Fashion-MNIST数据集，然后加载到内存中"""
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../data", train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../data", train=False, transform=trans, download=True)
    return (data.DataLoader(mnist_train, batch_size, shuffle=True,
                            num_workers=get_dataloader_workers()),
            data.DataLoader(mnist_test, batch_size, shuffle=False,
                            num_workers=get_dataloader_workers()))

# 测试封装函数
train_iter, test_iter = load_data_fashion_mnist(32, resize=64)
for X, y in train_iter:
    print(X.shape, X.dtype, y.shape, y.dtype)
    break
# 输出: torch.Size([32, 1, 64, 64]) torch.float32 torch.Size([32]) torch.int64
