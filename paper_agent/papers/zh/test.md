## 5 在LeWM中量化物理理解

在本节中，我们评估LeWM的隐空间(Latent Space)捕获动力学(Dynamics)的质量，或通过学习从嵌入(Embedding)中提取物理量(Physical Quantities)，或通过测量世界模型(world model)检测物理学变化的能力。

### 5.1 隐空间的物理结构

**探针物理量 (Probing Physical Quantities).** 作为衡量物理理解的第一个指标，我们评估哪些物理量可以从LeWM的隐表示中恢复出来。为此，训练了线性和非线性的探针来从给定的嵌入 (Embedding) 中预测感兴趣的物理量。在Push-T环境中的结果见表1。我们的方法始终优于PLDM，并且与大型预训练模型（如DINOv2）产生的表示保持竞争力。其他环境的探针结果见附录F.2。