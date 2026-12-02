# GCN优势验证实验设计与代码实现方案

## 文档目的

本文为 ABIDE CC200 脑功能连接分类项目设计一组可复现的 GCN 对照与消融实验，并给出接入现有代码的实现方案。实验目标是检验图邻居聚合、正负连接建模和脑区连接拓扑是否为跨站点分类带来可测量的增益。

本文描述的是待实施方案，不代表实验代码已经修改或这些新增实验已经运行。设计不预设 GCN 必须优于逻辑回归。若结果不支持优势，应按实际结果报告。

## 当前项目实现与已有结果

项目把每名受试者表示为一个 200 节点脑区图。每个节点有 5 个时间序列统计特征，每名受试者另有 3 个协变量。功能连接由 Pearson 相关计算，按每个节点绝对相关强度保留 top-k 邻居并对称化。正连接和负连接分别转换为非负邻接通道，再分别归一化。传统功能连接基线使用 Fisher-z 连接向量及协变量。

当前代码已经具备以下实验基础：

- 外层使用 Leave-One-Group-Out，按 SITE_ID 留出一个完整站点作为测试集。
- GCN 的内层验证使用 GroupShuffleSplit，按站点分组抽取验证数据。验证集用于早停，确定轮数后再使用整个外层训练集重新训练。
- 标准化参数从对应训练部分估计，应用于验证集或测试集。
- 现有比较包括协变量逻辑回归、Fisher-z 功能连接加协变量逻辑回归和有符号 GCN。
- 输出包括 pooled 折外指标、逐站点指标、逐受试者折外概率和 GCN 训练日志。

相关实现位于 **src/abide_gcn/model.py**、**src/abide_gcn/experiment.py** 和 **train_model.py**。

README 记录的一次完整评估约有 871 名受试者、20 个站点。记录的总体折外结果如下。

| 模型 | AUROC | 平衡准确率 |
|---|---:|---:|
| 协变量逻辑回归 | 0.578 | 0.548 |
| 功能连接加协变量逻辑回归 | 0.736 | 0.682 |
| 有符号 GCN | 0.533 | 0.523 |

这组已有结果没有显示 GCN 优于功能连接逻辑回归。新增实验的价值在于区分两种可能性：GCN 的邻居聚合本身没有贡献，或当前 GCN 的输入、图构造和训练配置尚未有效利用连接信息。新增实验不能通过挑选有利随机种子或测试折来制造模型优势。

## 研究问题与假设

### 主要研究问题

在相同站点留出划分下，有符号 GCN 的站外预测是否优于传统功能连接逻辑回归？相对于仅使用节点自身特征的模型，GCN 的邻居消息传递是否带来稳定的额外收益？

### 预先定义的假设

- **H1，整体预测表现**。完整 GCN 的 pooled 折外 AUROC 高于功能连接加协变量逻辑回归。
- **H2，图卷积增量贡献**。完整 GCN 的 pooled 折外 AUROC 高于关闭邻居消息传递的 GCN 消融。
- **H3，连接符号贡献**。分别建模正负边的完整 GCN 优于只使用正边、只使用负边，以及不区分符号的无符号图。
- **H4，跨站点稳定性**。完整 GCN 的增益不由单个大站点贡献，站点级变化方向和置信区间也支持总体结果。

H1 和 H2 是主要对比。H3 和 H4 是机制与稳健性分析。若主要对比不支持预设假设，应报告无增益或结果不确定。

## 实验组与对照组

全部模型使用相同的外层站点折。传统模型沿用已有实现。新增 GCN 变体共享节点特征、协变量、训练轮数上限、优化器、类别权重和早停规则。

| 编号 | 模型 | 输入和处理 | 主要解释 |
|---|---|---|---|
| M0 | 协变量逻辑回归 | 年龄、性别、平均帧位移 | 背景变量基线 |
| M1 | 功能连接逻辑回归 | Fisher-z 全连接向量与协变量 | 当前主要传统基线 |
| G0 | 完整有符号 GCN | 节点特征、正负邻接通道、协变量 | 当前 GCN 主模型 |
| G1 | 无邻居消息 GCN | 与 G0 相同，但正负邻接均置零 | 估计节点自身变换和池化能达到的表现 |
| G2 | 正边 GCN | 只保留正邻接 | 检查正连接的贡献 |
| G3 | 负边 GCN | 只保留负邻接 | 检查负连接的贡献 |
| G4 | 无符号图 GCN | 从绝对相关矩阵构造单一邻接，再使用相同 GCN 主干 | 检查保留边权但忽略符号的效果 |
| G5 | ROI-连接对应关系扰动 | 保持连接统计特性，打乱边与节点特征之间的对应关系 | 可选的拓扑对照 |

G0 对 M1 检验整个模型流程是否占优。G0 对 G1 是图卷积增量贡献的核心消融。G0 对 G2、G3 和 G4 检查符号建模。G5 属于可选分析，建议在核心对照完成后再加入。

G1 中保留两层模型、节点自变换、池化层和分类头，仅屏蔽邻接消息。这样保留主要模型路径和优化流程。正负边投影层会因为输入为零而不接收有效梯度，所以参数总数虽然相同，有效参数数目会更少。论文中应把 G1 称为“关闭邻居消息的消融”，不要称为严格参数匹配的独立 MLP。

## 数据划分与训练控制

### 外层测试

沿用项目当前 Leave-One-Group-Out 评估。每个站点轮流成为外层测试集，其余站点作为外层训练集。每名受试者只在其所属站点作为测试站点时产生一次外层折外预测。

所有模型共享同一组外层划分，不允许某个模型使用随机受试者划分、另一个模型使用站点划分。站点编号不作为模型分类特征。

### 内层验证与早停

每个外层折只在外层训练站点中执行 GroupShuffleSplit。当前代码使用一个站点分组的 20% 验证拆分。内层训练集负责拟合权重，内层验证集负责选择最佳轮数。选定轮数后，模型重新初始化，并在完整外层训练集上训练该轮数，再预测外层测试站点。

外层测试标签和测试损失不得用于早停、超参数选择或阈值选择。当前使用固定的 0.5 分类阈值，AUROC 使用预测概率计算。

### 标准化与类别不平衡

节点特征和协变量的均值、标准差只从当前内层训练部分估计。早停后重新训练外层训练集时，再用完整外层训练集重新估计标准化参数。外层测试数据只接受变换，不参与参数拟合。

沿用加权交叉熵，类别权重仅由当前训练部分标签计算。传统逻辑回归沿用训练折内的 StandardScaler 与 class_weight="balanced"。

### 重复随机种子

建议至少运行 5 个预先固定的种子，例如 42 至 46。每个种子覆盖全部外层站点折。每个种子下，所有 GCN 变体使用相同的内层拆分种子，便于配对比较。不同种子用于量化初始化和内层分组拆分造成的波动。

不应只报告其中表现最好的种子。报告每个模型跨种子的指标分布，并给出跨种子平均概率对应的总体指标。

## 指标与统计分析

### 主要指标

- **AUROC** 作为主要阈值无关指标。
- **平衡准确率** 作为主要阈值相关指标，以降低类别比例对普通准确率的影响。
- **敏感度、特异度和准确率** 作为辅助指标。
- **总体 pooled 指标** 按现有方式把所有受试者的外层折外预测合并后计算。
- **站点宏平均指标** 先对每个留出站点计算指标，再对站点等权平均。它用于补充 pooled 指标对大站点权重更高的问题。
- **逐站点指标** 同时报告每站点样本数、AUROC、平衡准确率、敏感度和特异度。

每个测试站点按现有数据校验都应包含两个标签类别。若新增数据筛选造成这一条件不满足，应先修复样本或划分条件，不应让该站点 AUROC 被静默忽略。

### 配对差异与不确定性

核心报告量为同一外层折、同一受试者上的配对差值：

- ΔAUROC = AUROC(G0) − AUROC(M1)
- ΔAUROC = AUROC(G0) − AUROC(G1)
- Δ平衡准确率 = 平衡准确率(G0) − 平衡准确率(M1 或 G1)

建议基于站点簇进行配对 bootstrap，重采样单位为留出站点，至少 2,000 次重复，并在每次重采样中对模型使用相同的站点样本。报告差值的 95% 置信区间。不要将同一站点内的受试者当作完全独立样本进行普通个体级 bootstrap。

20 个站点仍是有限数量。bootstrap 区间和逐站点结果应作为跨站点不确定性描述，不应夸大为对所有临床机构的保证。模型间多项次要比较可使用 Holm 校正，或明确标为探索性分析。主要分析聚焦 H1 和 H2，避免在很多变体和指标中只挑选显著结果。

### 判断标准

- 若 G0 优于 M1，同时优于 G1，且配对差值区间支持正向增益，可表述为本数据和站点留出设置下，图模型整体表现更好且邻居聚合提供增量信息。
- 若 G0 优于 G1 但未优于 M1，可表述为图结构对 GCN 有贡献，但尚未优于传统功能连接分类器。
- 若 G0 与 G1 相近，当前证据不支持邻居消息传递带来额外收益。
- 若 G0 优于 M1 但不优于 G1，不能把收益归因于图结构，应检查节点特征、容量、正则化和训练差异。
- 若结论只在某个随机种子或少数站点成立，应报告结果不稳定，不宣称稳定的 GCN 优势。
- 若新增结果仍与 README 中记录的 GCN 较弱表现一致，应保留该负结果，并讨论站点异质性、样本量、图阈值和模型方差。

## 代码实施方案

### 文件修改范围

建议把消融逻辑作为新实验入口加入，减少对当前训练流程的影响。

| 文件 | 拟修改内容 |
|---|---|
| src/abide_gcn/model.py | 为 ConnectomeGCN 增加图模式参数，默认值保持 signed |
| src/abide_gcn/experiment.py | 新增跨种子消融实验函数，复用当前折划分、标准化、早停、重训练和指标函数 |
| train_model.py | 新增命令行开关和重复种子数，调用消融实验函数 |
| README.md | 实验完成后补充运行命令、输出文件和真实结果 |
| tests/ | 增加图模式、折外预测完整性和无数据泄漏检查 |

缓存数据结构不需要更改。每位受试者已有的 node_features、positive_adjacency、negative_adjacency、covariates、labels、sites 和 fc_edges 已足够运行核心消融。

### 在 model.py 中加入图模式

建议增加 GraphMode 类型，并给 ConnectomeGCN 一个默认有符号模式。默认模式必须与当前实现相同，使 train_final_gcn 和 use_model 的现有调用继续使用完整 signed GCN。

核心参考代码如下。

~~~python
from typing import Literal

GraphMode = Literal[
    "signed",
    "none",
    "positive_only",
    "negative_only",
]


class ConnectomeGCN(nn.Module):
    def __init__(
        self,
        node_feature_dim: int = 5,
        covariate_dim: int = 3,
        hidden_dim: int = 32,
        dropout: float = 0.35,
        graph_mode: GraphMode = "signed",
    ) -> None:
        super().__init__()

        valid_modes = {
            "signed",
            "none",
            "positive_only",
            "negative_only",
        }
        if graph_mode not in valid_modes:
            raise ValueError(f"Unsupported graph mode: {graph_mode}")

        self.graph_mode = graph_mode
        self.dropout = dropout
        self.graph_conv1 = SignedGraphConvolution(node_feature_dim, hidden_dim)
        self.graph_conv2 = SignedGraphConvolution(hidden_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + covariate_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def _select_graph_channels(
        self,
        positive_adjacency: torch.Tensor,
        negative_adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.graph_mode == "none":
            return (
                torch.zeros_like(positive_adjacency),
                torch.zeros_like(negative_adjacency),
            )

        if self.graph_mode == "positive_only":
            return (
                positive_adjacency,
                torch.zeros_like(negative_adjacency),
            )

        if self.graph_mode == "negative_only":
            return (
                torch.zeros_like(positive_adjacency),
                negative_adjacency,
            )

        return positive_adjacency, negative_adjacency
~~~

在 ConnectomeGCN.forward 开头调用通道选择函数，再把返回的邻接矩阵传入现有两层卷积。

~~~python
positive_adjacency, negative_adjacency = self._select_graph_channels(
    positive_adjacency,
    negative_adjacency,
)

hidden = self.graph_conv1(
    node_features,
    positive_adjacency,
    negative_adjacency,
)
~~~

第二层仍使用相同的正负邻接通道。mean/max pooling、协变量拼接和分类头不变。这样 G0、G1、G2、G3 使用相同的前向路径和分类头，变量集中在是否启用正负邻居消息。

增加 graph_mode 只增加普通 Python 属性，不新增可训练参数。现有 state_dict 键名不变，默认模式仍为 signed。实现后仍需运行一次 checkpoint 加载测试，确认已有模型兼容。

### 无符号图的构造方式

现有 positive_adjacency 和 negative_adjacency 已分别做归一化。由于两条通道分别归一化，不能直接把它们相加并称为无符号绝对相关图。G4 应从 fc_edges 恢复原始 Pearson 相关，再构造绝对值邻接，并对合并后的邻接执行一次归一化。

fc_edges 保存的是 Fisher-z 上三角，所以恢复相关系数时使用 tanh。每个受试者的处理顺序应与 data.py 中 _connectome 一致：

1. 用 tanh(fc_edges) 恢复 Pearson 相关系数。
2. 对称填充 200 × 200 矩阵，并把对角线清零。
3. 按每个节点绝对相关 top-k 选边。
4. 对选边掩码对称化。
5. 以掩码内 abs(correlation) 作为无符号边权。
6. 使用 data.py 已有的 _normalize_adjacency 对这个单一矩阵归一化。

示意代码如下。实际实现可放入 data.py，或在 experiment.py 中调用共享的数据处理函数，避免复制归一化算法。

~~~python
def _unsigned_adjacency_from_fc_edges(
    fc_edges: np.ndarray,
    top_k: int,
) -> np.ndarray:
    upper_i, upper_j = np.triu_indices(N_ROIS, k=1)
    unsigned_graphs = []

    for edge_values in fc_edges:
        correlation = np.zeros((N_ROIS, N_ROIS), dtype=np.float32)
        recovered = np.tanh(edge_values).astype(np.float32)
        correlation[upper_i, upper_j] = recovered
        correlation[upper_j, upper_i] = recovered

        neighbors_per_node = min(max(int(top_k), 1), N_ROIS - 1)
        strongest = np.argpartition(
            np.abs(correlation),
            -neighbors_per_node,
            axis=1,
        )[:, -neighbors_per_node:]

        mask = np.zeros((N_ROIS, N_ROIS), dtype=bool)
        rows = np.arange(N_ROIS)[:, None]
        mask[rows, strongest] = True
        mask = np.logical_or(mask, mask.T)
        np.fill_diagonal(mask, False)

        unsigned_raw = np.where(mask, np.abs(correlation), 0.0)
        unsigned_graphs.append(_normalize_adjacency(unsigned_raw))

    return np.stack(unsigned_graphs).astype(np.float32)
~~~

实际代码需确认 _normalize_adjacency 可被该函数复用。当前 ConnectomeDataset 不保存 top_k，因此应将 CLI 的 args.top_k 传给新增实验函数。不要把缓存里的两条已归一化 signed adjacency 直接相加作为 G4。

### 在 experiment.py 中复用当前折内训练逻辑

建议给 _fit_gcn_for_site_fold 增加 graph_mode 参数，并在内层验证模型和外层训练模型两处都传入它。

~~~python
def _fit_gcn_for_site_fold(
    dataset: ConnectomeDataset,
    outer_train: np.ndarray,
    outer_test: np.ndarray,
    device: torch.device,
    seed: int,
    batch_size: int,
    max_epochs: int,
    patience: int,
    hidden_dim: int,
    graph_mode: GraphMode = "signed",
) -> tuple[np.ndarray, int, float]:
    # 保留当前的站点分组内层验证、训练折标准化和早停流程。

    model = ConnectomeGCN(
        hidden_dim=hidden_dim,
        graph_mode=graph_mode,
    ).to(device)

    # 其余训练步骤沿用现有实现。
~~~

该函数中目前有两个 ConnectomeGCN 实例化位置。一个用于内层 early stopping，另一个用于选定轮数后的外层训练重拟合。两处都必须传入相同 graph_mode，否则早停模型与测试模型的图输入定义会不一致。

新增一个独立入口，例如 run_gcn_ablation_experiment。它负责准备同一组外层折，循环随机种子和 GCN 变体，并调用已有 _fit_gcn_for_site_fold。推荐保留 run_experiment 当前行为，让用户可单独选择运行新实验。

~~~python
GRAPH_VARIANTS = {
    "signed_gcn": "signed",
    "no_message_passing": "none",
    "positive_only_gcn": "positive_only",
    "negative_only_gcn": "negative_only",
}


def run_gcn_ablation_experiment(
    dataset: ConnectomeDataset,
    output_dir: Path,
    device_name: str = "auto",
    batch_size: int = 32,
    max_epochs: int = 100,
    patience: int = 12,
    hidden_dim: int = 32,
    seed: int = 42,
    n_seeds: int = 5,
    top_k: int = 20,
) -> pd.DataFrame:
    outer_splits = list(
        LeaveOneGroupOut().split(
            np.zeros(len(dataset.labels)),
            dataset.labels,
            groups=dataset.sites,
        )
    )

    prediction_rows = []
    site_metric_rows = []
    training_rows = []

    for repeat_index in range(n_seeds):
        repeat_seed = seed + repeat_index

        for fold_number, (outer_train, outer_test) in enumerate(
            outer_splits,
            start=1,
        ):
            for model_name, graph_mode in GRAPH_VARIANTS.items():
                fold_seed = repeat_seed * 1000 + fold_number
                seed_everything(fold_seed)

                probabilities, best_epoch, validation_loss = (
                    _fit_gcn_for_site_fold(
                        dataset=dataset,
                        outer_train=outer_train,
                        outer_test=outer_test,
                        device=device,
                        seed=fold_seed,
                        batch_size=batch_size,
                        max_epochs=max_epochs,
                        patience=patience,
                        hidden_dim=hidden_dim,
                        graph_mode=graph_mode,
                    )
                )

                # 保存该折预测、站点指标与训练日志。
~~~

上面是控制流示意，不是可直接复制替换的完整函数。正式实现时还需在函数开头完成 device 校验、验证 dataset、创建输出目录，并将每位受试者的预测逐行写入 prediction_rows。所有变体必须使用相同的 outer_splits。若某一变体在某一折训练失败，应将站点、种子和错误写入日志并让运行失败可见，不应静默删除该折结果。

循环顺序可以按“种子、外层折、模型变体”组织。为确保严格配对，同一重复种子和外层折内的各变体应使用同一 fold_seed。模型权重会不同，但随机数流起点一致。不同变体独立训练，不能共享已训练权重。

M0 和 M1 是确定性的逻辑回归，可以在每个外层折中只拟合一次。若输出长表与不同 GCN 种子对应，建议为每个种子保留同一份基线预测记录，或在统计汇总时明确按同一个基线预测与每个 GCN 种子配对。不要把复制后的基线行误当作多次独立模型运行。

### 折外预测与结果表结构

建议新增结果文件，不覆盖原有结果文件。

**ablation_oof_predictions.csv** 每行对应一个受试者、模型、随机种子和外层折，至少包含以下列：

~~~text
seed, repeat, fold, site, subject_id, model, label, probability
~~~

同一受试者在一个种子下，每个模型必须正好有一条外层折外预测。文件应保存概率，而不只是 0/1 标签，以便重算 AUROC 和其他阈值指标。

**ablation_metrics_by_site.csv** 至少包含：

~~~text
seed, repeat, fold, site, model, n,
auroc, balanced_accuracy, accuracy, sensitivity, specificity
~~~

**ablation_summary.csv** 至少包含：

~~~text
model, n_subjects, n_sites, seed_mean_auroc, seed_std_auroc,
pooled_auroc, macro_site_auroc, pooled_balanced_accuracy,
macro_site_balanced_accuracy, accuracy, sensitivity, specificity
~~~

**ablation_training_by_site.csv** 记录每个 GCN 变体和重复的 early stopping 信息：

~~~text
seed, repeat, fold, site, model, best_epoch, best_validation_loss
~~~

**ablation_contrasts.csv** 汇总 G0 对 M1、G0 对 G1 等预先定义比较的指标差值和区间。

图形至少新增一个按站点分组的指标对比图，以及一个 ΔAUROC 或 Δ平衡准确率及 95% 区间图。保留当前 summary_metrics.csv、metrics_by_site.csv、oof_predictions.csv 等文件，避免改变已有使用者依赖的表格结构。

当前 train_model.py 会从 gcn_training_by_site.csv 取 best_epoch 中位数，训练最终全数据 signed GCN。新增消融日志不能混入该文件，否则最终模型的轮数可能会被其他变体影响。让原有 gcn_training_by_site.csv 继续只记录当前 signed_gcn 评估，或在读取时显式筛选 model == "signed_gcn"。最终部署 checkpoint 仍使用默认 signed 模式。

### 命令行入口

建议在 train_model.py 增加两个参数：

~~~python
parser.add_argument(
    "--run-gcn-ablations",
    action="store_true",
    help="Run repeated site-held-out GCN ablation experiments.",
)
parser.add_argument(
    "--n-seeds",
    type=int,
    default=5,
    help="Number of fixed random seeds for the GCN ablation experiment.",
)
~~~

在现有 run_experiment 结束后，仅当 args.run_gcn_ablations 为 True 时调用新增函数，并传入同一个 dataset、device、batch_size、max_epochs、patience、hidden_dim、seed 和 top_k。

实施后预期运行命令如下。

~~~powershell
python train_model.py --data-dir data --output-dir outputs --device auto --run-gcn-ablations --n-seeds 5
~~~

未启用新开关时，现有运行方式应维持不变。若未来将完整 GCN 对照设为默认运行，也应先确认计算时间和结果文件规模可接受。

## 测试与验收清单

### 模型模式测试

- 默认 ConnectomeGCN 的 graph_mode 是 signed，旧调用不需要新增参数。
- signed 模式的输出与修改前相同，使用同一随机种子和权重时应逐元素一致。
- none 模式下改变 positive_adjacency 或 negative_adjacency 不应改变模型输出，数值容差内保持一致。测试时调用 eval() 关闭 dropout。
- positive_only 模式对 negative_adjacency 的变化不敏感。
- negative_only 模式对 positive_adjacency 的变化不敏感。
- 非法 graph_mode 应在模型构造时立即报错。
- 旧 checkpoint 能由 use_model.py 加载。

### 数据划分与输出测试

- 每个外层站点折只测试该站点。
- 每个受试者在每个 seed、每个模型下恰有一条折外预测。
- 每个站点和模型都有指标记录。
- 训练与测试索引无交集。
- 标准化均值与标准差只由训练数据拟合。
- 预测概率均为有限值，且处于 0 到 1。
- 汇总指标可从折外预测 CSV 独立重算。
- GCN 训练日志包含 seed、fold、site 和 model，最终模型训练仍从 signed_gcn 日志读取轮数。
- unsigned 邻接的边掩码和归一化逻辑与原始相关矩阵一致，不直接相加两条分别归一化的 signed 通道。

### 运行验收

正式运行前先执行一个 smoke test。可缩短 max_epochs、降低 n_seeds 并临时选一个外层折验证形状、反向传播、输出行数和指标写入。该测试结果只检查程序通路，不纳入正式结论。

正式运行后检查：

1. 外层站点数、受试者数与 participants.csv 一致。
2. 预测表中的受试者 ID、站点和标签与数据缓存一致。
3. 没有模型变体漏掉站点或种子。
4. 运行参数、软件版本、设备、top_k、seed 列表和日期写入实验配置文件。
5. 所有对比均来自同一批外层折外预测。
6. 保存运行日志和代码版本信息，确保结果可复核。

## 结果报告模板

结果部分可按以下顺序呈现：

1. 报告样本数、诊断组比例、站点数量和站点样本范围。
2. 列出 M0、M1、G0 及 GCN 消融的 pooled 和站点宏平均指标。
3. 首先解释 G0 对 M1 的整体预测差异。
4. 再解释 G0 对 G1 的图消息传递增量。
5. 展示各站点差异与随机种子波动。
6. 报告配对差值及区间，并讨论站点异质性和有限站点数。
7. 根据实际证据决定是否支持假设，不将模型表现解释为诊断准确性、疾病因果机制或跨域临床保证。

## 实施顺序

1. 给 ConnectomeGCN 增加默认兼容的 graph_mode，并通过单元测试。
2. 给 _fit_gcn_for_site_fold 增加 graph_mode，并确认训练和重训练都使用同一模式。
3. 新增 run_gcn_ablation_experiment，先实现 signed、none、positive_only 和 negative_only。
4. 通过一个外层折的 smoke test 检查训练、预测与 CSV。
5. 加入跨种子运行、站点级统计和配对区间。
6. 单独实现无符号图构造并验证它复现 top-k 与归一化规则，再加入 G4。
7. 完成完整多站点评估后再决定是否扩展 G5。
8. 把真实运行结果与解读补充到 README 和课程报告。

## 局限性

- ABIDE 是多站点公开样本，站点差异、扫描协议和样本组成会影响模型迁移。
- 留一站点折的训练集高度重叠，站点级指标并非完全独立观测。
- 多个随机种子估计训练随机性，不会增加独立受试者或独立站点数量。
- 当前节点特征是每个 ROI 的时序统计摘要，可能不充分表达诊断相关信息。
- top-k、连接归一化、头动和站点差异都可能影响 GCN 结果。
- 额外消融和重复种子会增加训练时长，应先执行小规模 smoke test。
- 无论结果是否支持 GCN，项目结论都应限定在实际使用的数据、预处理流程和站点留出评估范围内。
