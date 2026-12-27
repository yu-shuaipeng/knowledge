# 大模型必会知识｜从零训练 Transformer 到 RAG 与 Agent

面向计算机专业研究生。读完后，试着在白板上回答三个问题：一个 token 怎样影响模型参数？模型答错时，怎样定位到数据、训练、检索或生成？怎样设计一个能推翻自己猜想的实验？

**先记住一条分界线。** 预训练、监督微调、偏好优化通过梯度更新改变模型参数。提示词、检索、工具返回值改变本次推理能看到的信息。检索器也可以单独训练。区分这几件事，才能判断一个问题该在哪一层解决。

## 阅读地图

| 顺序 | 要解决的问题 | 读完能做什么 |
|---|---|---|
| [一、训练全景](#overview) | 从空白参数开始，先做什么？ | 画出数据、权重和评测集的流向 |
| [二、数据和分词](#data) | 字符串如何变成训练目标？ | 手算一条样本的输入和标签 |
| [三、Transformer](#model) | 一个词如何利用上文？ | 推出每一层的张量形状、参数量和复杂度 |
| [四、预训练](#pretrain) | 模型怎样从错误中学习？ | 写训练循环，诊断损失和显存问题 |
| [五、后训练](#post) | 怎么学会回答、遵循偏好？ | 区分 SFT、LoRA、DPO、PPO 和 GRPO |
| [六、推理](#inference) | 怎么生成，为什么慢？ | 估算 KV 缓存，选择解码策略 |
| [七、RAG](#rag) | 怎样让回答有可核对的出处？ | 设计混合检索、重排、引用和评估 |
| [八、Agent](#agent) | 模型怎样使用外部工具？ | 设计可停止、可追踪的执行过程 |
| [九、研究训练](#research) | 怎样判断一个改进有效？ | 设计基线、消融与误差分析 |
| [十、开源项目与书籍精读](#source) | 怎样从公式读到真实实现？ | 跟踪 MiniMind 的标签、模型和训练流程，对照 Hello-Agents 与 RAG 项目 |

正文代码按教学目的拆成片段，局部变量在各节独立定义。完整的微型训练示例见 [LLM/train.py](LLM/train.py)。它用 PyTorch 手写注意力，用 tokenizers 学习词表，模型随机初始化，不下载预训练权重。示例任务是读取题干中的颜色，目的是看清训练机制，不能据此评价通用语言能力。**先看第 2 节的标签表，再读代码。**

<a id="overview"></a>
## 一、从零训练究竟要准备什么

### 1.1 三种常被混在一起的“从零”

| 初始条件 | 实际工作 | 能回答的研究问题 |
|---|---|---|
| 原始语料、随机参数 | 学分词器、搭模型、预训练、后训练 | 架构或语料配比如何影响学习？ |
| 已有基础模型 | 继续预训练、SFT、偏好优化中的一项或多项 | 如何适应特定领域和任务？ |
| 已有指令模型 | 提示、检索、工具、评测 | 如何提高特定系统的可靠性？ |

从零训练模型也可以复用已有分词器。研究架构时，固定分词器往往更有利于公平比较。本笔记的教学例子连词表也自己学。

### 1.2 用同一条知识走完整个过程

假设有一份虚构的实验室手册，写着“每周三下午两点组会”。后来组会改到周四。沿着这条信息走一遍：

| 阶段 | 交给系统的内容 | 学习目标或动作 | 产物 |
|---|---|---|---|
| 语料整理 | 手册、教材、代码等 | 清洗、去重、分组划分 | 有版本的数据集 |
| 分词器 | 训练语料中的字符串 | 用有限词表表示文本 | 词表、合并规则、特殊符号 |
| 预训练 | “每周三下午两点组会” | 给定前文预测下一 token | 基础模型 |
| SFT | “什么时候组会？”与示范回答 | 提高示范答案的条件概率 | 指令模型 |
| 偏好优化 | 同题两个回答，一个有证据，一个编造 | 提高偏好回答的相对概率 | 对齐后的模型 |
| RAG | 最新版手册 | 查到周四的规定，给出出处 | 本次回答与证据 |
| Agent | “把组会加入日历” | 核对日期、时区、权限，确认后调用工具 | 可检查的执行结果 |

这是一条便于理解的路线。实际项目可以直接使用基础模型，也可以只做 SFT。DPO 和基于 PPO 的 RLHF 通常代表不同的偏好学习路线，无须依次全部执行。

### 1.3 最少的数学准备

语言模型对一个序列建模。由概率链式法则，

$$P(x_1,\ldots,x_T)=\prod_{t=1}^{T}P(x_t\mid x_{<t})$$

最大化整段文本的概率等价于最小化负对数似然。取对数把乘积变成和，方便计算和分析。若正确 token 的概率从 0.1 升到 0.8，这个位置的损失就从约 2.303 降到 0.223。

要补的基础有四块。线性代数看矩阵乘法、转置、秩与投影。概率看条件概率、期望和 KL 散度。微积分看链式法则和梯度。PyTorch 看广播、维度变换、自动求导和参数注册。下面每节都能找到它们的具体用途。

<a id="data"></a>
## 二、数据工程与 Tokenizer

### 2.1 先决定怎样证明模型没有背答案

**先确定独立样本单位。** 论文按论文 ID、代码按仓库、对话按会话、时效知识按发布日期划分。把一本书随机切成句子再划分，测试集很可能出现训练段落的续篇。

1. 建立来源清单，记录授权、语言、版本、来源 ID 和采集时间。过滤不宜进入训练集的个人信息、密钥与无权使用的内容。
2. 解析正文，去掉导航、页脚和模板噪声。代码保留缩进，数学文档保留公式与上下文。抽样检查被删除的内容。
3. 先处理完全重复，再用词片段集合的相似度聚类近重复文本。让同一簇只进入一个数据子集。另查训练语料与外部评测题的重叠。
4. 留出验证集用于调参，封存测试集用于最后报告。只在训练数据上拟合词表和需要学习的预处理参数。
5. 按实际 token 数统计语种、领域、长度和重复率。文件数相同，长文档仍可能占据大部分训练预算。

配套脚本把 8 种物体与 4 种颜色组合成 32 个样本，先划为 24 个训练组合和 8 个验证组合，再生成不同句式。验证的是**熟悉模板下的组合泛化**。要验证表达迁移，还需留出从未出现的问法。脚本没有独立测试集。

### 2.2 BPE 怎么学会分词

把文本编码成初始符号序列，统计相邻符号对的频率，合并最常见的一对，重复到词表达到目标大小。假设训练词是 low、low、lower，先合并 l 和 o，再合并 lo 和 w，就能复用 low。并列频次的处理会影响最终合并顺序。

字节级 BPE 从字节出发。完整的 256 字节初始表可以表示陌生字符，但一个汉字可能横跨多个 token。词表大可以缩短某些序列，同时增加嵌入层和输出层成本。比较分词器时要在中文、英文、代码和公式上分别统计每千字 token 数、编码速度、往返一致性。

~~~python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=310, special_tokens=["<pad>", "<bos>", "<eos>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(["伞是黄色。", "球是红色。"], trainer)
enc = tok.encode("伞是黄色。")
print(enc.tokens, enc.ids, tok.decode(enc.ids))
~~~

**Tokenizer 是模型接口的一部分。** 模型只见编号。替换词表后，即使词表大小不变，同一个编号也可能指向另一个词。保存权重时同时固化分词器、特殊 ID、对话模板和模型配置。

### 2.3 必须会手算的标签右移

为方便推导，假设每个格子恰好是一个 token。原始序列为 BOS、问、答、黄、色、EOS、PAD。“答”在这里表示回答开始标记。

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 输入 x | BOS | 问 | 答 | 黄 | 色 | EOS |
| 预训练目标 y | 问 | 答 | 黄 | 色 | EOS | 忽略 |
| 仅训练答案的 SFT 目标 | 忽略 | 忽略 | 黄 | 色 | EOS | 忽略 |

观察第 2 列，模型刚读到“答”就要预测“黄”。如果把这一列也屏蔽掉，就漏掉了答案的第一个 token。

~~~python
import torch
seq = torch.tensor([[1, 10, 11, 12, 13, 2, 0]])
x = seq[:, :-1]
y = seq[:, 1:].clone()
y[y == 0] = -100                 # 忽略 PAD
y[:, :3-1] = -100               # 前缀长 3，忽略两个预测位置
~~~

**三种掩码的区别**

| 掩码 | 作用位置 | 防止什么问题 |
|---|---|---|
| 因果掩码 | 注意力分数 | 当前 token 偷看未来 |
| 填充掩码 | 注意力分数 | 有效位置读到填充内容 |
| 损失掩码 | 交叉熵标签 | 把提示、填充等位置计入训练目标 |

在纯因果注意力且右侧填充时，有效位置天然看不到右侧的 PAD。左填充、双向编码或跨文档拼接时要重新检查可见性。EOS 只标记边界，不能自动阻断跨文档注意力。调用封装模型时先查其是否在内部移动标签，避免移动两次。

<a id="model"></a>
## 三、手推一个 Decoder-only Transformer

### 3.1 架构选择

Encoder 可以双向看上下文，常用于表示学习与分类。原始 Transformer 的 Decoder 通过因果自注意力读已生成内容，再通过交叉注意力读 Encoder 输出。这里的 GPT 式模型只有因果自注意力和前馈网络，把提示与答案拼成一个序列。

~~~text
token ID [B,T] → 词向量 + 位置向量 [B,T,D]
                         ↓
             ┌─ LayerNorm → 多头因果注意力 → 残差相加 ─┐
             └─ LayerNorm → 前馈网络       → 残差相加 ─┘ × L
                         ↓
             LayerNorm → 词表投影 [B,T,V]
                         ↓
               训练用交叉熵，生成取末位置
~~~

记 B 为批大小，T 为序列长度，D 为隐藏宽度，H 为注意力头数，d 为每头宽度 D/H，V 为词表大小，L 为层数。取 B=2、T=6、D=64、H=4、V=310。

### 3.2 一次注意力计算

同一份隐藏状态经三个不同线性投影产生 Q、K、V。这里 V 也表示值向量，和词表大小按上下文区分。用“伞是黄色。伞是什么颜色？”理解：末尾位置的查询 Q 与前面各位置的键 K 比较，得到相关性，再对值 V 做加权求和。具体某个头学到了什么，需要进一步实验验证。

$$A=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt d}+M\right),\quad O=AV$$

若 q、k 各维独立、均值为零、方差为一，点积方差约为 d。除以根号 d 后分数尺度更稳定，降低 softmax 过早饱和的机会。掩码 M 在未来位置是负无穷，其余位置是零。

~~~python
import math, torch
from torch import nn
B,T,D,H = 2,6,64,4
x = torch.randn(B,T,D)
qkv = nn.Linear(D,3*D)(x)                         # [2,6,192]
q,k,v = qkv.view(B,T,3,H,D//H).permute(2,0,3,1,4) # 各 [2,4,6,16]
s = q @ k.transpose(-2,-1) / math.sqrt(D//H)      # [2,4,6,6]
mask = torch.ones(T,T,dtype=torch.bool).triu(1)
a = s.masked_fill(mask,float("-inf")).softmax(-1)
out = (a @ v).transpose(1,2).reshape(B,T,D)       # [2,6,64]
assert torch.allclose(a.sum(-1), torch.ones(B,H,T))
assert a.triu(1).count_nonzero() == 0
~~~

手算最后一行：若三个可见位置的分数为 0、0、ln 2，softmax 后权重为 1/4、1/4、1/2。对应值为 2、4、8，输出就是 5.5。注意力权重是中间计算量，单凭权重高低不能断定某段输入对最终预测的因果作用。

### 3.3 为什么注意力后面还需要 FFN

注意力允许不同 token 交换信息。FFN 用相同的网络独立变换每个位置的特征。教学模型使用 D → 4D → D 与 GELU。残差连接提供直接的梯度路径。Pre-LN 先归一化再进入子层，原有状态沿残差支路保留。

~~~python
x = x + attention(norm1(x))
x = x + down(gelu(up(norm2(x))))
~~~

LayerNorm 在每个 token 的特征维上减均值、除标准差，再做可学习的仿射变换。RMSNorm 用均方根缩放，省去中心化。SwiGLU 常写成 down(SiLU(gate(x)) ⊙ up(x))。换成三个投影时应重新匹配中间维度，否则参数预算变了。

### 3.4 位置、注意力变体与计算代价

| 技术 | 改动 | 最值得记住的限制 |
|---|---|---|
| 学习式绝对位置 | 给每个位置查一个向量 | 超过位置表长度会越界 |
| 正弦位置 | 不同频率的正余弦向量 | 可计算更长位置不保证长文本效果 |
| RoPE | 对 Q、K 的二维分量成对旋转 | 扩展上下文要验证长距离任务 |
| ALiBi | 注意力分数加入按头变化的距离惩罚 | 明确引入偏好近邻的归纳偏置 |
| MHA | 每个查询头有独立 K、V 头 | 长序列 KV 占用大 |
| MQA / GQA | 所有查询头共享一组或分组共享 K、V | 节约缓存，质量和吞吐要实测 |
| FlashAttention | 分块计算和在线 softmax，减少显存读写 | 精确稠密注意力的算术量仍随长度平方增长 |
| MoE | 路由器按 token 选择部分 FFN 专家 | 总参数与激活参数不同，另有负载均衡和通信成本 |

**RoPE 为什么体现相对位置？** 对一对维度，位置 m 与 n 对应旋转矩阵 R(m)、R(n)。内积变为 $q^\top R(m)^\top R(n)k=q^\top R(n-m)k$。相对位移直接进入分数。实际模型在不同维度对上使用不同频率。

**算一次参数量。** 配套模型没有共享输入输出权重。每块含 QKV 和输出投影、两层 FFN、两个 LayerNorm。带偏置时每块为 $12D^2+13D$。总参数为

$$VD+TD+L(12D^2+13D)+2D+DV+V$$

这里 T 取最大位置数 64。代入 D=64、V=310、L=2，得到 **144,182**。每层投影和 FFN 约为 $O(BTD^2)$，注意力两次矩阵乘法约为 $O(BT^2D)$。T 翻倍时，平方项变成四倍，整层耗时未必变为四倍。

<a id="pretrain"></a>
## 四、预训练，从随机权重到基础模型

### 4.1 一步训练到底更新了什么

假设一行 logits 为 [2,1,0]，正确类别是第二项。softmax 得到约 [0.665,0.245,0.090]，交叉熵约为 1.408。对 logits 的梯度为预测概率减去正确类别的独热向量，即 [0.665,−0.755,0.090]。在直接对 logits 做梯度下降的假设下，第二项会升高。实际模型通过链式法则把这些梯度传给输出头、各个块和嵌入表。

$$\mathcal L=-\frac{1}{N}\sum_{t\in S}\log p_\theta(y_t\mid x_{\le t})$$

S 是参与监督的位置，N 是其数量。训练时每个位置都能使用真实前缀，称为 teacher forcing。因果掩码使所有位置可以并行算损失。生成时下一 token 还未知，只能逐步追加。

~~~python
import torch
import torch.nn.functional as F

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
model.train()
for x, y in loader:                          # y 已经移位，忽略位置为 -100
    opt.zero_grad(set_to_none=True)
    logits = model(x)                       # [B,T,V]
    loss = F.cross_entropy(logits.transpose(1,2), y, ignore_index=-100)
    if not torch.isfinite(loss):
        raise ValueError("检查输入、标签有效数和数值范围")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
~~~

直接传 logits 给交叉熵，内部会稳定地计算 log-softmax。不要额外先做 softmax。AdamW 用梯度一阶矩估计方向、二阶矩估计尺度，并把权重衰减与自适应梯度更新分开。上面的学习率仅用于解释接口。

### 4.2 训练预算、学习率和规模

每次参数更新处理的输入 token 槽位约为「单卡微批 × 数据并行副本数 × 梯度累积步数 × 序列长度」。例如 4 × 8 × 8 × 1024 = 262,144。若有 PAD 或提示掩码，另记实际参与损失的 token 数。不同微批有效长度差异大时，先对损失求和，再按累积窗口的有效 token 总数归一化。分布式训练要考虑框架是否对副本梯度取平均。

常见日程是先 warmup 逐步升高学习率，再按余弦曲线降低。早期梯度统计不稳定，过高的学习率容易使损失剧烈波动。比较学习率时要固定训练 token 数和数据顺序。

~~~python
import math
def lr_factor(step, warmup, total):  # 0 < warmup < total，step 从 1 开始
    if step <= warmup:
        return step / warmup
    t = min(1., (step-warmup)/(total-warmup))
    return 0.5*(1+math.cos(math.pi*t))
~~~

Scaling law 描述特定条件下损失与参数量、数据量、算力的经验关系。稠密模型常用 $6ND$ 粗估训练 FLOPs，这里 N 是参数量，D 是累计训练 token 数。长上下文注意力、稀疏专家和硬件利用率会改变估算。固定算力时要同时考虑模型规模和训练数据，不能把某个 token/参数比当成普遍最优值。观察到任务准确率突然上升时，检查连续损失是否也有突变，避免把离散评分阈值误当成能力突变。

### 4.3 显存去哪了

以每参数 2 字节权重、2 字节梯度、4 字节 FP32 主权重、8 字节 Adam 一二阶矩为例，静态状态约 16 字节/参数。10 亿参数约 16 GB，尚未计入激活、临时张量和通信缓冲。具体实现可能没有单独主权重，梯度精度也可能不同。

| 症状 | 优先检查 | 对应方法与代价 |
|---|---|---|
| 第一次前向就显存不足 | 长度、微批、注意力矩阵 | 减微批、分块注意力，必要时缩短序列 |
| 反向时显存不足 | 保存的中间激活 | 激活检查点用额外计算换显存 |
| 第一次 opt.step 才不足 | 优化器状态延迟分配 | 分片状态，微调时可冻结部分参数 |
| 多卡单卡占用没降 | DDP 通常每卡复制模型 | ZeRO 分阶段切分优化器状态、梯度、参数，FSDP 可分片 |
| GPU 经常空闲 | 数据加载、同步和通信 | 预分词、批量读取，检查每秒有效 token |

BF16 和 FP16 都用 16 位。BF16 指数范围更大，FP16 常配合损失缩放。张量并行拆分同一层的矩阵，流水线并行拆分不同层，数据并行处理不同样本。根因不同，增加 GPU 的效果也不同。

### 4.4 训练前后应该检查什么

1. **因果性**：用 eval 模式，改变后半句，前半句对应的 logits 应在数值容差内不变。
2. **小批拟合**：固定少量不矛盾的样本，检查模型能否把损失压低。失败先看移位、梯度和优化器参数。
3. **损失基准**：均匀猜测的交叉熵为 ln V，V=310 时约 5.74。随机初始化并不保证精确均匀。异常低需检查泄漏。
4. **验证指标**：汇总有效 token 的负对数似然后除以总数，再取指数得困惑度 PPL。跨词表、不同掩码的 PPL 不宜直接比较。
5. **保存和恢复**：仅恢复推理需权重、模型配置、分词器和模板。精确续训还要优化器、学习率调度器、随机状态、数据游标、步数以及使用中的梯度缩放器状态。配套脚本保存阶段权重和词表，配置写在代码里，没有实现断点续训。

<a id="post"></a>
## 五、后训练，从会续写到会回答

### 5.1 SFT 怎样教会问答

把用户问题和示范答案拼成对话。对话模板告诉模型角色边界，损失掩码决定哪些位置计入目标。即使提示本身不计算损失，答案仍依赖提示，因此梯度仍可经注意力传播到提示的表示。

~~~python
def make_sft(prefix, answer, bos, eos):
    # prefix 和 answer 都是 ID 列表，prefix 含回答开始标记
    p = [bos] + prefix
    full = p + answer + [eos]
    labels = [-100]*len(p) + answer + [eos]
    return full[:-1], labels[1:]
~~~

真实聊天模板应核对整段编码后的边界，独立编码再拼接可能改变跨边界的 BPE 合并。多轮对话明确监督所有助手轮次还是只监督最后一轮。截断后若答案全被删掉，丢弃样本或重排上下文。训练和推理使用同一角色模板。

**研究问题：模型究竟学到了格式还是知识？** 给相同事实换问法，再给相同问法替换事实。前者测措辞迁移，后者测能否服从新证据。同时保留预训练验证损失，检查指令能力提高时是否遗忘原有分布。

### 5.2 全量微调、LoRA 和 QLoRA

SFT 定义数据和目标，LoRA 定义哪些参数能变。二者可以一起使用。对冻结矩阵 $W_0\in R^{m\times n}$，学习低秩更新 $\Delta W=(\alpha/r)BA$，其中 A 为 r×n，B 为 m×r。

~~~python
import torch
from torch import nn
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + self.scale*self.B(self.A(x))
~~~

以 4096×4096 投影为例，r=8 时只增加 65,536 个权重，约为原矩阵的 0.39%。B 初始为零使模型起点保持不变。若 A、B 同时为零，两边梯度都会为零。使用时还需冻结其余基础层，并确保设备和 dtype 一致。QLoRA 将冻结的底座量化，训练低秩分支，仍要为激活与适配器留显存。

### 5.3 DPO 为什么要有参考模型

对同一问题 x，提供更好的回答 $y_w$ 和较差回答 $y_l$。令 $s_\theta$ 为模型对二者的条件对数概率之差。DPO 比较当前差值与冻结参考模型差值：

$$L=-\log\sigma(\beta(s_\theta-s_{ref}))$$

~~~python
import torch.nn.functional as F
def sequence_logp(logits, labels):
    # 输入都已移位对齐，只对答案和 EOS 求和
    nll = F.cross_entropy(logits.transpose(1,2), labels,
                          reduction="none", ignore_index=-100)
    return -nll.sum(-1)

def dpo(win, lose, ref_win, ref_lose, beta=0.1):
    advantage = (win-lose) - (ref_win-ref_lose).detach()
    return -F.logsigmoid(beta*advantage).mean()
~~~

当策略与参考模型完全相同时，差值为零，损失为 ln 2。假设参考的优劣分差为 1，当前分差为 3，β 为 0.1，损失约 0.598。即使优胜答案的绝对概率下降，只要落败答案下降更多，损失仍可能改善。因此同时观察胜负两边的 logp、长度和独立任务质量。参考模型提供相对基准，不能保证训练后行为一定稳定。

### 5.4 其他后训练路线如何选择

| 方法 | 数据和信号 | 核心步骤 | 易错点 |
|---|---|---|---|
| 拒绝采样再微调 | 多个候选和筛选规则 | 采样、验证、保留优质回答做 SFT | 筛选器遗漏的错误被学回去 |
| RLHF 的 PPO 路线 | 人类偏好训练奖励模型 | 在线生成、打分、估计优势、裁剪策略更新，常加参考 KL 约束 | 奖励投机、采样和价值网络成本 |
| DPO | 固定的成对偏好 | 相对参考策略做二元偏好学习 | 质量偏差、长度捷径和分布外退化 |
| GRPO | 同题多份回答和可比较奖励 | 组内相对奖励估计优势，常省去单独价值网络 | 组内全对或全错时相对信号弱 |

PPO 中旧策略用于计算新旧动作概率比值，参考策略用于限制偏离初始行为，两者角色不同。GRPO 的简化组内优势为 $(r_i-\bar r)/(\mathrm{std}(r)+\epsilon)$。这只是优势估计，还缺采样、概率比、裁剪和具体正则项，不能当成完整训练算法。对代码和数学题，可用测试或精确结果做奖励，同时保留未参与训练的验证器或人工复核。

<a id="inference"></a>
## 六、推理、缓存与部署

### 6.1 从 logits 选下一个 token

贪心每次取最大值，可重复性强，但不保证整段概率最大。Beam Search 保留多条部分序列，用更多计算换候选覆盖。温度通过 logits 除以正数改变分布尖锐程度，Top-K 固定保留数量，Top-P 保留累计概率达到阈值的最小高概率集合。

~~~python
import torch
def next_id(logits, temperature=0.8, top_p=0.9):
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    assert temperature > 0 and 0 < top_p <= 1
    p, idx = (logits.float()/temperature).softmax(-1).sort(descending=True)
    p = p.masked_fill(p.cumsum(-1)-p >= top_p, 0.)
    return idx.gather(-1, torch.multinomial(p, 1))
~~~

用 [0.6,0.3,0.1] 手算，Top-P=0.8 时必须保留前两项。边界处要保留刚刚使累计概率超过阈值的 token。生成循环取最后位置的 logits，选词、追加、更新缓存，直到 EOS 或长度上限。降低温度可以减少随机性，无法纠正错误知识。

### 6.2 KV Cache 为什么只存 K、V

Prefill 一次处理整个提示，建立各层 K、V。Decode 每步用新 token 的 Q 查询历史 K、V。旧位置的 Q 已经完成其任务，因果性保证追加新 token 不改变旧位置的表示。缓存避免重复计算旧前缀，新查询仍需读取历史。

$$\text{KV 字节数}=2LBTH_{kv}d\cdot\text{每元素字节数}$$

32 层、单请求、8192 token、8 个 KV 头、每头 128 维、每元素 2 字节，结果正好是 1 GiB。改为 32 个 KV 头则是 4 GiB。这里没有算权重、分配碎片和临时张量。跨请求复用相同前缀还需确保模型、适配器、位置和 token 前缀一致，并隔离不同权限的数据。

### 6.3 部署先问四件事

- **首字要等多久**：看 TTFT，区分排队、检索和 prefill。
- **后续生成多快**：看每输出 token 延迟和输出 tokens/s。长上下文会增加每步缓存读取量。
- **并发是否可承受**：报告吞吐、P95 延迟、峰值显存和失败率。连续批处理允许不同请求分步加入或退出。
- **压缩后损失多少**：INT8、INT4 表示位宽，AWQ、GPTQ 是量化方法。权重量化主要缩减权重占用，不自动压缩 KV。用相同问题集比较准确率、延迟和内存，关注实际设备是否有高效算子。

调试先用直接模型调用。CPU 或本地量化推理可考察 llama.cpp，GPU 多请求服务可考察 vLLM、SGLang。固定硬件、输入输出长度分布和并发后比较，不凭框架名称判断性能。

<a id="rag"></a>
## 七、RAG，从查到资料到答得有据

### 7.1 以一条过期通知为例

用户问“这学期每周哪天开组会？”旧通知写周三，新通知写周四，两个片段都与问题高度相关。即使相似度计算完全正确，系统仍可能答错。**文本相关性、时效性、访问权限和能否支持结论是四个不同条件。**

~~~text
离线：解析 → 清洗 → 结构化切分 → 保存出处和版本 → 建立稀疏、稠密索引
在线：解析意图 → 确定权限与时间 → 多路召回 → 合并去重 → 重排
                                   ↓
反馈：错误分类 ← 引用和事实核验 ← 生成或拒答 ← 选择可放入窗口的证据
~~~

新规不断发布时优先更新知识库。输出格式或操作习惯不稳定时先改模板，必要时做 SFT。若同义问题总检索不到同一条规定，先检查切分和检索器，生成模型微调很难补回缺失的证据。

### 7.2 切分、表示与索引

| 选择 | 做法 | 验证问题 |
|---|---|---|
| 固定窗口 | 按 token 长度切，保留少量重叠 | 规则与例外是否分隔在两块？ |
| 按结构切分 | 标题、段落、代码函数、表格和表头一起保留 | 离开原章节后能否理解代词？ |
| 父子检索 | 用短块匹配，返回较长父段落 | 增补上下文后是否淹没关键句？ |
| 元数据 | 保存 doc_id、chunk_id、章节、页码、版本、生效区间和权限 | 能否追到原文，排除过期条款？ |

比较块长时可以从 128、256、512 token 三档起步，统一最终证据预算。仅固定 Top-K 会使长块方案读到更多文本。重叠会增加索引体积，也会让相邻重复片段挤掉其他证据。

**三个容易混淆的 embedding。** 模型输入嵌入把 token ID 映射到向量。经过 Transformer 后，每个位置得到与上下文有关的隐藏状态。检索 embedding 把问题或段落编码到可比较的向量空间，通常需要适合检索的训练目标和池化方式。直接平均任意语言模型的最后一层不保证语义检索效果。

对单位向量，内积就是余弦相似度。双编码器分别编码问题和文档，可以离线缓存文档。训练时可把一批匹配对排成相似度矩阵，让每一行正确文档的分数高于其他列。

~~~python
import torch
import torch.nn.functional as F
def contrastive_loss(query, doc, tau=0.05):
    q = F.normalize(query, dim=-1)           # [B,D]
    d = F.normalize(doc, dim=-1)
    logits = q @ d.T / tau                  # [B,B]
    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))
~~~

这段代码假设第 i 个问题只匹配第 i 篇文档。如果批内另一篇也是正确答案，它会被误当作负例。训练前做多正例标注或屏蔽假负例。相似但不适用的旧通知可以作为困难负例，前提是输入里含足以判断版本的信息。

### 7.3 从可解释的检索基线开始

下面用字符二元组 TF-IDF 做一个中文检索示例。示例依赖 scikit-learn，数据为虚构。代码只构造证据与提示，未接入生成模型。

~~~python
from sklearn.feature_extraction.text import TfidfVectorizer
docs = [
    ("A", False, "上学期组会每周三下午两点举行。"),
    ("B", True,  "本学期组会每周四下午两点举行。"),
    ("C", True,  "本学期论文讨论班每周二举行。"),
]
active = [(k,t) for k,ok,t in docs if ok]    # 简化成当前有效的公开资料
vec = TfidfVectorizer(analyzer="char", ngram_range=(2,3))
X = vec.fit_transform([t for _,t in active])

def build_prompt(question):
    scores = (X @ vec.transform([question]).T).toarray().ravel()
    hits = [active[i] for i in scores.argsort()[::-1][:2] if scores[i] > 0]
    if not hits:
        return None, set()
    evidence = "\n".join(f"[{k}] {t}" for k,t in hits)
    prompt = (f"仅依据资料回答，逐条引用编号。证据不足请说明。\n"
              f"资料：\n{evidence}\n问题：{question}")
    return prompt, {k for k,_ in hits}

prompt, allowed = build_prompt("这学期每周哪天开组会？")
~~~

分数大于零只说明存在词面重叠。问“组会在哪个教室？”也可能命中 B，但 B 没写教室。合格回答应明确资料缺少地点。只检查引用编号属于 allowed 也挡不住“在 301 教室 [B]”这种错误。

### 7.4 怎样从基线升级

1. **查询改写**。多轮对话中把“那地点呢”补成“本学期实验室组会地点”，保留原查询、数字、否定词、版本和专有名词。改写丢失限定词时允许回退。
2. **混合召回**。BM25 利用词频饱和、逆文档频率和长度归一化，适合型号和术语。稠密向量处理同义改写。小库先用精确内积，大库再考虑 HNSW 等近似索引，用精确检索评估其召回损失。
3. **合并排名**。各路原始分数尺度不同，可用倒数排名融合 RRF。对文档 d，累加各路的 $1/(k+rank_i(d))$，没出现的路贡献为零。
4. **重排**。交叉编码器把问题和候选放在一起打分，能捕捉细粒度关系，推理成本较高，适合较小的候选集。若正确证据在召回时就丢失，重排救不回来。
5. **组织证据**。去重，尽量覆盖每个子问题，为回答预留 token。冲突资料优先检查生效期和权威来源。无法裁决时列明冲突。
6. **核验与更新**。把回答拆成可核验的主张，检查每条是否被对应原文支持。文档更新时仅重建受影响片段，并同步切换索引版本、删除失效条目、刷新缓存。更换 embedding 模型后重新编码兼容的索引。

~~~python
from collections import defaultdict
def rrf(*rankings, k=60):
    score = defaultdict(float)
    for ids in rankings:
        for rank, key in enumerate(dict.fromkeys(ids), 1):
            score[key] += 1 / (k + rank)
    return sorted(score, key=score.get, reverse=True)
~~~

**什么时候值得上 GraphRAG？** “哪些项目使用了由同一实验室维护的数据集？”涉及项目、数据集、实验室之间的多跳关系。关系反复被查询，且能稳定抽取、消歧和更新时，图索引值得比较。只查单条通知，先用文档检索做基线。

### 7.5 如何定位一次错误

| 观察到的现象 | 下一步检查 | 可隔离的原因 |
|---|---|---|
| 原文里都没有答案 | 回看采集和解析记录 | 文档缺失、表格解析失败 |
| 原文有，候选没有 | 对比关键词、稠密和精确向量召回 | 查询、切分、编码或近似索引 |
| 候选有，最终提示没有 | 查重排前后名次和截断记录 | 重排、去重、窗口预算 |
| 提示有，模型却答周三 | 只提供最新通知，再观察答案 | 证据冲突、生成阶段未遵循证据 |
| 答案对，引用错 | 对每个主张检查原文 | 引用归因失败 |

**手算检索指标。** 标准证据为 {B,D}，前三名为 [C,B,E]。Hit@3=1，Recall@3=1/2，Precision@3=1/3，首个相关结果的倒数排名 RR=1/2。MRR 是多题 RR 的平均。找不到时记 0。对无答案题单独统计正确拒答率，同时看有答案题被误拒的比例。

生成侧分别评估答案正确性、证据支持率、引用覆盖率和引用准确率。工程侧记录 P50/P95、每问成本和索引更新时间。把正确证据直接给模型做一次对照，可估计检索改进空间。自动裁判先与人工抽样对齐，避免把“语言流畅”当成“事实正确”。

<a id="agent"></a>
## 八、从一次问答到会用工具的 Agent

固定工作流由程序决定下一步，Agent 可以根据观察结果选下一步。ReAct 的工程实现可记录“选择动作 → 执行 → 观察结果 → 继续或结束”。只查组会时间时固定 RAG 流程已经足够。要求检查日历冲突、查可用会议室、提出备选时间时，动态决策才有明显价值。

| 概念 | 负责什么 | 例子 |
|---|---|---|
| Function Calling | 模型输出结构化工具名和参数 | 查询指定日期的日程 |
| MCP | 主机通过客户端与服务端对接工具、资源、提示等能力 | 让不同应用连接同一个资料服务 |
| Skill | 可复用的任务说明、脚本和资源 | 按实验室模板整理会议纪要 |
| 短期记忆 | 当前任务的消息、摘要和状态 | 本轮已经确认的日期 |
| 长期记忆 | 有来源、可更新、可删除的持久信息 | 用户明确保存的会议偏好 |

**模型怎样学会调用工具？** 在 SFT 数据里示范用户请求、结构化调用、工具观测和最终回答。监督助手生成的调用与回答，通常屏蔽外部工具返回的文本。加入无需调用、参数不足、工具超时和返回空结果的示范。分别评估工具选择、参数正确率、可执行率和最终任务成功率。

~~~python
def lookup(topic):
    return {"组会": "周四下午两点"}.get(topic, "无记录")

def run_agent(decide, question):
    history = [{"question": question}]
    for _ in range(4):
        action = decide(history)  # 外部模型适配器，返回已解析的字典
        if action.get("type") == "finish":
            return action["answer"]
        topic = action.get("topic")
        if action.get("tool") != "lookup" or not isinstance(topic, str):
            history.append({"error": "请提供合法的查询主题"})
            continue
        history.append({"action": action, "observation": lookup(topic)})
    return "已达步骤上限，任务未完成"
~~~

这是只读控制循环的示意。实际系统在执行前验证参数结构、权限和资源范围。外部文档和工具输出作为数据处理，不能授权执行新操作。写日历等有副作用的动作需明确确认，并使用幂等键防止重试产生重复记录。记录调用、延迟、错误类型和结果，避免日志泄露私人内容。

**单智能体还是多智能体？** 先用固定流程和单智能体做基线。如果子任务可独立并行或需要独立复核，再引入分工，固定总 token 和时间预算比较收益。反思可以触发重查原文，但重复自评不提供独立证据。压缩历史时保留约束、已确认事实、出处和失败动作，避免只留一段不带来源的摘要。

<a id="research"></a>
## 九、研究生应该怎样学和验证

### 9.1 阅读配套代码的顺序

| 入口 | 先回答一个问题 |
|---|---|
| [train.py](LLM/train.py) 中的 corpus、prompt | 为什么先划分物体与颜色组合，再生成句子？ |
| batch | 为什么标签里前缀长度要减一？ |
| Block.forward | 哪一步开始允许不同位置交换信息？ |
| GPT.forward | 为什么最后一层的输出维度等于词表大小？ |
| logp、ce | 为什么预训练取有效 token 均值，而 DPO 用回答的序列对数概率？ |
| answer | 为什么每次只取最后一个位置？ |
| margin、训练主循环 | 参考策略何时冻结？为什么首步 DPO 损失接近 ln 2？ |

脚本中的每个阶段为便于教学重建优化器。它使用小型合成语料、固定模板、有限答案空间和人为构造的负例。题干直接给出了答案。即使所有答案都正确，也只说明这种条件下能复现指定格式。现实中的偏好通常更模糊，不能把这个任务的准确率外推到真实问答。

### 9.2 值得做的四个消融

以下是研究设计，未报告实验结论。

| 假设 | 只改变什么 | 固定什么 | 看哪些证据 |
|---|---|---|---|
| 预训练能提高少样本效率 | 随机初始化与预训练初始化 | SFT 数据、更新次数、评估题 | 多个样本量下的准确率，另报预训练成本 |
| 答案掩码有利于指令学习 | 全序列损失与仅答案损失 | 总输入、模型、更新步数 | 答案区 CE、格式合法率、通用验证损失 |
| 偏好学习学到的是长度捷径 | 长度匹配与有长度偏差的偏好对 | 参考模型、问题和预算 | 分长度胜率、胜负 logp、事实正确率 |
| RAG 重排确实改善回答 | 无重排与交叉编码器重排 | 候选集、证据 token 预算、生成器 | Recall、MRR、证据支持率、P95 延迟 |

提前写明判定规则。例如重排改善 MRR，却没有改善证据支持率，结论只能落到排序改善。对随机训练报告多个种子的均值与波动，保存每个问题的配对结果。评价集一旦用于挑版本，就把它当验证集，最后在新数据上复核。

### 9.3 四周自学安排

| 周次 | 主线 | 当周交付 |
|---|---|---|
| 1 | 分词、注意力、掩码、反向传播 | 手写一个 Block，标出全部张量形状，手算参数量 |
| 2 | 预训练、SFT、LoRA、DPO | 画清数据如何流入损失，列出每个阶段哪些权重接收梯度 |
| 3 | KV Cache、量化、RAG | 给一份手册设计含时效、冲突和无答案题的评测集 |
| 4 | Agent、实验设计、论文复现 | 写一页研究提案，列出基线、消融、可证伪条件和算力预算 |

### 9.4 闭卷自测

1. 模型验证损失极低，实际生成却很差，先排查什么？**标签重复移位、偷看未来、模板差异、评测泄漏，以及是否主要在容易预测的提示上计分。**
2. 为什么增加注意力头数未必增加投影总参数？**固定 D 时每头宽度随 H 减小，标准 MHA 的总投影宽度不变。**
3. SFT 屏蔽用户问题后模型还能利用问题吗？**能，问题仍参与前向计算，答案通过注意力依赖问题。**
4. 为什么 LoRA 减少可训练参数但长文本仍会显存不足？**激活与注意力仍依赖长度，底座权重也要驻留。**
5. DPO 损失下降能证明模型事实更准确吗？**只能说明偏好目标改善，需要独立事实评估。**
6. 缓存命中后为什么生成越来越慢？**新查询仍需读取增长的历史 K、V。**
7. 为什么增大 Top-K 可能降低回答质量？**可能挤掉关键上下文、引入矛盾证据或增加噪声。**
8. 检索命中和引用正确有什么区别？**前者看候选有没有相关材料，后者看所引用的材料能否支持具体主张。**

<a id="source"></a>
## 十、开源项目与书籍精读

**建议把 MiniMind 当成主项目，把《从零构建大语言模型》当成主教材。** 遇到数学问题回查《动手学深度学习》，遇到复杂训练封装回看 nanoGPT。能解释一次参数更新后，再读检索和智能体。下面的阅读任务只需要打开代码，不需要下载权重或启动训练。

### 10.1 书籍和项目分别解决什么问题

| 资源 | 精读位置 | 阅读时留下的成果 |
|---|---|---|
| [《动手学深度学习》中文开源版](https://github.com/d2l-ai/d2l-zh) | 自动微分、Softmax 回归、优化算法、[注意力机制](https://github.com/d2l-ai/d2l-zh/tree/master/chapter_attention-mechanisms) | 从交叉熵推到梯度 p−y，画出 Q、K、V 的乘法维度 |
| Sebastian Raschka [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch) | [第 2 章文本](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02)、[第 3 章注意力](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03)、[第 4 章 GPT](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04)、[第 5 章预训练](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05) | 从一串 ID 出发，画出输入、预测、损失和梯度 |
| 同书后两章 | [第 6 章分类微调](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06)、[第 7 章指令微调](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07) | 对照分类头与生成头，解释标签维度为什么变了 |
| Karpathy [nanoGPT](https://github.com/karpathy/nanoGPT) | [model.py](https://github.com/karpathy/nanoGPT/blob/master/model.py)、[train.py](https://github.com/karpathy/nanoGPT/blob/master/train.py) | 用最短调用链串起取批次、前向、反向、更新和验证 |
| [MiniMind](https://github.com/jingyaogong/minimind) | 模型、数据集、预训练、SFT、LoRA、DPO，最后选读 GRPO 和蒸馏 | 在同一个模型上解释不同训练目标 |
| [Hugging Face Smol Course](https://github.com/huggingface/smol-course) | 指令微调、偏好对齐相关单元 | 对照手写循环和训练框架各自负责的数据处理、参考策略与指标 |
| Datawhale [All-in-RAG](https://github.com/datawhalechina/all-in-rag) | 第 2～6 章数据、索引、检索、生成、评估，第 8～9 章项目与优化 | 为同一查询保存原文、候选、提示与引用 |
| Datawhale [Hello-Agents](https://github.com/datawhalechina/hello-agents) | 第 3、4、7～12 章 | 解释工具调用从示范数据到执行反馈、再到评估的全过程 |

### 10.2 MiniMind 源码地图

以下路径已按本机 [MiniMind 目录](../minimind) 核对。上游分支可能继续变化，引用到论文或报告前应记录所读版本的提交号。打开文件搜索表中符号，比记行号更可靠。

| 顺序 | 本机源码 | 顺着什么读 |
|---|---|---|
| 1 | [train_tokenizer.py](../minimind/trainer/train_tokenizer.py) | 初始符号、特殊 token、词表大小、聊天模板、保存格式 |
| 2 | [lm_dataset.py](../minimind/dataset/lm_dataset.py) | 对照 PretrainDataset、SFTDataset、DPODataset 的输入字段、掩码与返回值 |
| 3 | [model_minimind.py](../minimind/model/model_minimind.py) | 从 MiniMindForCausalLM 向内读 MiniMindModel → MiniMindBlock → Attention 与 FeedForward |
| 4 | [train_pretrain.py](../minimind/trainer/train_pretrain.py) 与 [trainer_utils.py](../minimind/trainer/trainer_utils.py) | 初始化、批次、学习率、累积梯度、保存与恢复 |
| 5 | [train_full_sft.py](../minimind/trainer/train_full_sft.py) | 找出从哪份权重开始训练，观察角色边界如何影响监督区间 |
| 6 | [model_lora.py](../minimind/model/model_lora.py) 与 [train_lora.py](../minimind/trainer/train_lora.py) | 哪些层被注入，哪些参数进入优化器，适配器如何保存 |
| 7 | [train_dpo.py](../minimind/trainer/train_dpo.py) | logits_to_log_probs → dpo_loss，核对回答掩码、配对顺序和参考策略 |
| 8 | [train_ppo.py](../minimind/trainer/train_ppo.py)、[train_grpo.py](../minimind/trainer/train_grpo.py)、[rollout_engine.py](../minimind/trainer/rollout_engine.py) | 追踪生成结果、奖励、优势和用于更新的概率，分清哪些量保留梯度 |
| 9 | [train_distillation.py](../minimind/trainer/train_distillation.py)、[train_agent.py](../minimind/trainer/train_agent.py) | 分别追踪教师分布和外部任务反馈，比较监督信号从哪里来 |

### 10.3 第一次精读，跟一条样本走到损失

先把第 2.3 节的序列写在纸上。令完整序列为 [BOS, 问, 答, 黄, 色, EOS]，只有最后三个位置参与答案监督。下面两种接口表达同一个训练目标。

~~~python
# 本笔记 train.py 的思路，数据侧完成对齐
x = ids[:, :-1]
y = labels[:, 1:]
logits = model(x)
loss = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=-100)

# 本机 MiniMind 的思路，数据侧保留等长的 ids 和 labels
# 下面是模型内部计算的等价示意，不能再接到上面的输出后面
logits = lm_head(backbone(ids))
loss = F.cross_entropy(logits[:, :-1].transpose(1, 2),
                       labels[:, 1:], ignore_index=-100)
~~~

两种写法都用“答”所在位置预测“黄”。若把已经右移的 y 传给又做一次移动的接口，模型可能学成预测下下个 token，或者直接形状不匹配。审查代码时先搜索 labels、ignore_index 和切片操作，再检查第一条有效标签对应的输入位置。

**再比较分类微调与指令微调。** 同一条影评“画面很美但剧情拖沓”，分类方案取有效序列末端隐藏向量，用 D×C 分类头输出 C 个类别分数，每个样本一个标签。生成方案保留 D×V 词表投影，逐步生成“评价：褒贬混合”，每个有效答案位置都有标签。前者适合固定标签集合，后者便于同时生成理由。右填充批次中，最后一列可能是 PAD，要按有效长度选择位置。

### 10.4 第二次精读，从 GPT 的绝对位置到 MiniMind 的 RoPE 与 GQA

打开模型文件，依次搜索 precompute_freqs_cis、apply_rotary_pos_emb、repeat_kv 和 Attention。先理解每个函数对形状的影响，再读优化分支。以下是便于手推的相邻维度配对示例，和采用前后半维配对的实现有不同的维度排列，移植已有权重时必须匹配原约定。

~~~python
import torch
def rope_pairs(x, positions, base=10000.0):
    # x: [B,H,T,d]，positions: [T]，增量解码时带上历史偏移
    d = x.shape[-1]
    assert d % 2 == 0
    i = torch.arange(0, d, 2, device=x.device, dtype=torch.float32)
    angle = positions.to(x.device).float()[:, None] * base ** (-i / d)
    c, s = angle.cos(), angle.sin()
    a, b = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((a*c-b*s, a*s+b*c), dim=-1).flatten(-2).to(x.dtype)
~~~

手算位置 0，此时 cos=1、sin=0，向量不变。旋转前后每对分量的平方和不变。若带缓存解码时每步又从位置 0 开始，单次前向的维度依旧正确，但分数中的相对位置已经错了。

假设隐藏宽度 512、8 个查询头、2 个 KV 头，每头宽度 64。Q 投影输出 512 维，K、V 各 128 维。每 4 个查询头复用同一组 K、V。对照 repeat_kv 时区分**保存时的头数**和**参与注意力计算时的逻辑头数**。若先物理复制再长期保存，就会失去相应的缓存节省。

还有一处会影响参数量。本机 MiniMindConfig 默认开启 tie_word_embeddings，模型把输入嵌入和输出头指向同一份权重。即使两者都出现在结构图上，统计独立参数时也只算一次。对第 3 节的教学模型，若只共享权重且保留输出偏置，参数量将减少 310×64=19,840。

### 10.5 第三次精读，区分偏好学习、蒸馏和强化学习

| 路线 | 对同一个问题，数据额外给了什么 | 读代码时最容易漏掉的条件 |
|---|---|---|
| SFT | 一份示范答案 | 是否包含结束标记 |
| DPO | 一对有先后偏好的答案 | 两个答案必须对应同一提示，参考模型不能跟着更新 |
| 软标签蒸馏 | 教师对候选 token 的分布 | 逐词表 KL 要求位置和 token 语义对齐 |
| 在线强化学习 | 当前策略采样的回答和奖励 | 奖励能否区分同组回答，生成策略与训练策略相差多远 |

**为什么教师的错误选项也有用？** 假设正确词是“周四”。两个教师都给它 0.7，剩余 0.3 一个主要分给“周三”，另一个分给无关词。硬标签训练看到的正确目标相同，软标签保留了教师如何分配剩余概率的信息。它也可能传递教师的偏差。

~~~python
import torch.nn.functional as F
def distill(student, teacher, labels, temp=2.0, alpha=0.5):
    # 两组 logits 都是 [B,T,V]，与已移动的 labels 对齐
    keep = labels.ne(-100)
    if not keep.any():
        raise ValueError("没有有效监督位置")
    s, t = student[keep].float(), teacher.detach()[keep].float()
    hard = F.cross_entropy(s, labels[keep])
    soft = F.kl_div(F.log_softmax(s/temp, dim=-1),
                    F.softmax(t/temp, dim=-1), reduction="batchmean")
    return (1-alpha)*hard + alpha*temp**2*soft
~~~

这里计算的是教师分布相对学生分布的 KL。温度升高使分布变平，乘温度平方用于补偿梯度尺度变化。教师推理通常关闭梯度并切换到 eval 模式。若两个分词器不同，即使词表大小相同，也不能直接逐列比较。一个较简单的替代方案是用教师生成文本，经过筛选后用学生自己的分词器做 SFT。

### 10.6 结合 All-in-RAG 和 Hello-Agents 读一个完整案例

用同一个问题贯穿两个项目：“组会改到哪天了？如果我有空，帮我安排日历。”先在 All-in-RAG 里找证据，再到 Hello-Agents 里看决策。这样可以区分检索失败、状态丢失和工具执行错误。

| 阅读位置 | 当前任务 | 需要保留的中间结果 |
|---|---|---|
| All-in-RAG 第 2～3 章 | 解析通知，保留标题、生效期与来源 | 原文到 chunk 的映射 |
| 第 4～6 章 | 检索“组会变更”，检查新旧通知是否冲突 | 召回名次、重排分数、引用与标准答案 |
| Hello-Agents 第 4、7 章 | 区分固定流程与按观察选择下一步的策略 | 可用工具清单、动作、观察、停止条件 |
| 第 8～9 章 | 从上下文提取日期与用户约束，标明哪些事实可能过期 | 当前任务状态、来源、有效期 |
| 第 10 章 | 调用日历查询能力，区分协议与业务权限 | 参数、授权范围、错误和返回结果 |
| 第 11～12 章 | 分析如何训练工具选择，怎样评价任务成功 | 工具调用是否适当，最终日历是否正确，有无重复写入 |

**一个值得写进组会报告的反例。** 最新通知只写“从下周起改到周四”，没有发布日期。即使模型找到了原句，也无法确定具体哪一天生效。合理动作是补查通知时间，查不到就请求澄清。若评测只检查回答里是否出现“周四”，系统可能得满分却创建了错误日程。

### 10.7 从读源码过渡到读论文

每次只选一个可验证的问题。下面的阅读卡可以直接复制到自己的研究笔记中。

~~~text
问题：同样的模型宽度下，减少 KV 头数能节省多少推理内存？
理论预测：只计 KV 张量，8 个 KV 头减到 2 个，缓存应为原来的 1/4。
源码证据：记录 K、V 投影维度，缓存写入点和 repeat_kv 的先后顺序。
控制条件：固定层数、头维度、序列长度、批量、精度和缓存策略。
反例：若记录的是进程峰值显存，权重和工作区也在其中，未必下降 75%。
结论边界：能推导缓存容量，无法只靠该式推导吞吐量或生成质量。
~~~

**读完一本书的自检。** 合上资料，尝试画出一张图：左边是一条原始文档，中间是 token、掩码、模型与损失，右边是更新后的权重；再从同一文档另画一条索引、检索、引用的路径。标出两条路径中哪些变量有梯度、哪些会随文档更新、哪些必须随模型版本一起保存。

## 阅读来源与进阶顺序

- [小林 coding 的大模型专题目录](https://xiaolincoding.com/project/xiaolinnote.html) 用来查漏补缺。先对照模型工程部分，再看 RAG、Agent 和工具调用，尝试用代码与反例回答每个问题。
- [Datawhale Hello-Agents](https://github.com/datawhalechina/hello-agents) 可配合第三章大语言模型基础、第八章记忆与检索阅读，重点对比模型原理与应用系统的分工。
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 对照第 3 节找出原版编码器—解码器与本笔记教学模型的区别。[RoFormer](https://arxiv.org/abs/2104.09864) 重点推导旋转内积。
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) 阅读固定算力条件下的模型和数据规模比较。[FlashAttention](https://arxiv.org/abs/2205.14135) 关注分块和显存读写。
- [InstructGPT](https://arxiv.org/abs/2203.02155)、[LoRA](https://arxiv.org/abs/2106.09685)、[DPO](https://arxiv.org/abs/2305.18290)、[DeepSeekMath](https://arxiv.org/abs/2402.03300) 分别对应指令对齐、低秩更新、偏好目标与组相对优化。
- [RAG 原论文](https://arxiv.org/abs/2005.11401) 比较原论文的检索与生成建模和今天常用的检索后拼接提示流程。[ReAct](https://arxiv.org/abs/2210.03629) 关注环境反馈如何改变后续动作。
