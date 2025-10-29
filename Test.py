import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def proportion_guide():
    # 参数初始化
    deltaT = 0.1  # 时间间隔(s)
    Sm = 0.6 * deltaT  # 导弹移动距离/步长
    St = 0.42 * deltaT  # 载机移动距离/步长
    max_steps = 600  # 最大迭代次数
    m = 3  # 比例导引系数

    # 预分配内存空间
    Xm = np.zeros(max_steps)
    Ym = np.zeros(max_steps)
    Zm = np.zeros(max_steps)
    X1 = np.zeros(max_steps)
    Y1 = np.zeros(max_steps)
    Z1 = np.zeros(max_steps)
    r = np.zeros(max_steps)
    q = np.zeros(max_steps)
    theta = np.zeros(max_steps)
    a = np.zeros(max_steps)

    # 初始化位置矩阵
    pmr = np.zeros((3, max_steps))  # 导弹位置 (x,y,z)
    ptr = np.zeros((3, max_steps))  # 载机位置 (x,y,z)

    # 初始位置
    ptr[:, 0] = [25, 5, 10]  # 载机初始位置
    pmr[:, 0] = [0, 0, 0]  # 导弹初始位置

    for k in range(1, max_steps):
        # 载机运动方程
        ptr[:, k] = [
            25 - 0.42 * np.cos(np.pi / 6) * deltaT * k,
            5,
            10 + 0.42 * np.sin(np.pi / 6) * k * deltaT
        ]

        # 计算相对距离
        r[k - 1] = np.linalg.norm(ptr[:, k - 1] - pmr[:, k - 1])

        # 计算几何参数
        c = np.linalg.norm(ptr[:, k] - pmr[:, k - 1])
        beta = np.arccos((r[k - 1] ** 2 + St ** 2 - c ** 2) / (2 * r[k - 1] * St))
        deltaQ = np.arccos((r[k - 1] ** 2 - St ** 2 + c ** 2) / (2 * r[k - 1] * c))

        # 处理虚数情况
        beta = beta.real if np.isreal(beta) else 1e-7
        deltaQ = deltaQ.real if np.isreal(deltaQ) else 1e-7

        # 三次迭代计算
        for _ in range(3):
            q[k] = q[k - 1] + deltaQ
            theta[k] = theta[k - 1] + m * deltaQ
            a[k] = theta[k] - q[k]

            c1 = r[k - 1] * np.sin(beta) / np.sin(a[k - 1] + beta)
            c2 = r[k - 1] * np.sin(a[k - 1]) / np.sin(a[k - 1] + beta)
            c3 = np.sqrt((c1 - Sm) ** 2 + (c2 - St) ** 2 +
                         2 * (c1 - Sm) * (c2 - St) * np.cos(a[k] + beta))

            deltaQ = a[k] - np.arccos(
                ((c1 - Sm) ** 2 + c3 ** 2 - (c2 - St) ** 2) /
                (2 * (c1 - Sm) * c3))
            deltaQ = deltaQ.real if np.isreal(deltaQ) else 1e-7

        # 更新位置
        X1[k] = ptr[0, k - 1] + c2 / St * (ptr[0, k] - ptr[0, k - 1])
        Y1[k] = ptr[1, k - 1] + c2 / St * (ptr[1, k] - ptr[1, k - 1])
        Z1[k] = ptr[2, k - 1] + c2 / St * (ptr[2, k] - ptr[2, k - 1])

        Xm[k] = pmr[0, k - 1] + Sm / c1 * (X1[k] - pmr[0, k - 1])
        Ym[k] = pmr[1, k - 1] + Sm / c1 * (Y1[k] - pmr[1, k - 1])
        Zm[k] = pmr[2, k - 1] + Sm / c1 * (Z1[k] - pmr[2, k - 1])

        pmr[:, k] = [Xm[k], Ym[k], Zm[k]]
        r[k] = np.linalg.norm(ptr[:, k] - pmr[:, k])

        if r[k] < 0.06:
            break

    print(f"遭遇时间：{0.1 * k:.1f}s")

    # 三维可视化
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # 绘制导弹和载机轨迹
    ax.plot(pmr[0, :k], pmr[1, :k], pmr[2, :k], label='Missile Trail', c='g')
    ax.plot(ptr[0, :k], ptr[1, :k], ptr[2, :k], label='Plane Trail', c='r')

    # 添加标注和样式设置
    ax.set_xlim([0, 25])
    ax.set_ylim([0, 5])
    ax.set_zlim([0, 25])
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Z-axis')
    ax.set_title('Proportional Navigation when m=3')
    ax.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    proportion_guide()
