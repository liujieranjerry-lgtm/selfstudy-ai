# 23 — 记忆与检索：让智能体记住你，也让它查得到事实

> 本文是 selfstudy-ai 自学笔记的第 23 篇。
>
> 材料来源：Datawhale Hello-Agents 第八章《记忆与检索》（链接见文末）

你先跟一个 AI 助手聊了半小时：说清了自己的技术背景、正在学的方向、上次做到哪一步。第二天打开同一个助手，它礼貌地问你：“请问有什么可以帮您？”

这不是助手态度不好，而是它本来就没有“昨天”。主流大语言模型在设计上是**无状态**的：每一次请求都是一次独立计算，模型本身不自动保存上一次对话。我们平时觉得它在“记住”，其实是应用把历史消息重新拼进提示词再发一遍——历史一断，记忆就断。

另一半问题更隐蔽：模型知道的东西只来自训练数据。训练有个时间截止点，之后发生的事它不知道；某个垂直领域的细节它未必学得够深；它还可能把不确定的东西讲得很确定。

这一篇只讲一件事的两个侧面：**怎么让智能体记住（记忆系统）**，以及**怎么让智能体在回答前先去查（检索增强生成，RAG）**。材料用一个框架把这两件事都落成了可运行的代码，我们顺着它的思路，从认知科学讲到底层存储，再讲到一个能用的文档问答助手。

## 1. 先立靶：智能体的两个先天缺口

### 1.1 缺口一：无状态带来的遗忘

“无状态”这个词需要拆开看，因为它最容易被误解成“模型没有记忆能力”。

模型的能力来自参数——参数是训练时固定下来的。一次请求进去、一次结果出来，中间发生的一切在请求结束后就没了。所以从模型这个组件看，它没有存放历史的地方。

但一个聊天应用可以替它存放：把之前的对话当成文本，跟新问题一起送进去。这样模型每次拿到的都是“包含历史的完整材料”，表现上就像记得。代价是这套机制只在应用层存在，一旦应用不保存、或者保存的那部分被截断，记忆就消失了。

材料用一个具体例子把这件事说透了：

```python
from hello_agents import SimpleAgent, HelloAgentsLLM

agent = SimpleAgent(name="学习助手", llm=HelloAgentsLLM())
response1 = agent.run("我叫张三，正在学习Python，目前掌握了基础语法")

# 新的会话，例如重启程序后重新创建Agent
agent = SimpleAgent(name="学习助手", llm=HelloAgentsLLM())
response2 = agent.run("你还记得我的学习进度吗？")
```

第一句里，`SimpleAgent` 会把对话暂存在自己内部的一个历史列表里，所以同一个实例、同一个进程里的连续对话确实能带上最近上下文。但重启程序、换一个实例，这份历史就没了；它也不会长期保存、不会按相关性被检索回来、不会按重要性被筛选。

这种“临时历史”带来四类具体损失，值得逐条记住，因为它们决定了后面每个设计要做的事：

- **上下文丢失**：长对话里早期的重要信息会被挤出可处理范围。
- **个性化缺失**：助手记不住你的偏好、习惯、技术栈。
- **学习能力受限**：它无法从过去的成功或失败里改进。
- **一致性受损**：同一个话题，前后两轮可能给出互相矛盾的说法。

### 1.2 缺口二：内置知识的边界

第二个缺口不在“记不住”，而在“知道什么”。

大语言模型的全部知识来自训练数据。这带来四个问题：训练数据有时间截止点，新信息它不知道；通用模型在特定领域的深度可能不够；没有依据时容易生成看似合理但不准确的内容；即使答对了，也常常说不出依据。

RAG 的思路正好补这里：**在模型开口之前，先去外部知识库（文档、数据库、接口）里找出最相关的片段，把片段作为上下文和问题一起交给模型**。模型负责把材料组织成通顺答案，事实来源交给外部材料负责。

两个缺口、两套解法，这是本章的总纲：**记忆系统解决“它该记住什么”，RAG 解决“它该依据什么”**。

## 2. 从认知科学借一张图纸

在动手之前，材料先做了一件很多人会跳过的事：看看人类记忆是怎么组织的。这不是装饰，后面每一层技术设计都能在人类的记忆分类里找到对应。

认知心理学把记忆分成三层。

- **感觉记忆（Sensory Memory）**：持续时间极短，约 0.5 到 3 秒，容量巨大，负责短暂保留感官刚接收到的原始信息。
- **工作记忆（Working Memory）**：持续 15 到 30 秒，容量有限（常被概括为 7±2 个项目），负责当前任务正在处理的信息。
- **长期记忆（Long-term Memory）**：持续很久，容量几乎无限，进一步分为**程序性记忆**（技能和习惯，比如骑车）和**陈述性记忆**（能用语言表达的知识）。

陈述性记忆又往下分两枝：**语义记忆**装一般知识和概念，比如“巴黎是法国首都”；**情景记忆**装个人经历和事件，比如“昨天会议上讨论了什么”。

这个结构里有两个关键机制，比分类本身更重要：

- **分层不是按容量分的，是按“用途和存活时间”分的。** 感觉记忆只够支撑当下这一瞬，工作记忆只服务当前任务，长期记忆服务一生。每一层都在回答“这份信息要用多久”。
- **长期记忆不是凭空产生的。** 短期信息要经过反复使用或重要性判断，才被固化下来。这就是后面要讲的“整合”。

材料把记忆的完整生命周期拆成五个阶段，每个阶段后面都会变成一个技术动作：

**编码（Encoding）→ 存储（Storage）→ 检索（Retrieval）→ 整合（Consolidation）→ 遗忘（Forgetting）**。

编码是把感知到的东西转换成可保存的形式；存储是把它放进记忆系统；检索是按需要取出来；整合是把短期信息转为长期；遗忘是删掉不重要或过时的内容。

前三个词大家都不陌生，后两个才是这套系统真正的设计难点——一个只会往里存的记忆系统，用不了多久就会变成一个又慢又乱、还经常翻出过时内容的仓库。

## 3. 记忆系统的整体架构：四种记忆，四层结构

### 3.1 四种记忆类型，各管一段

模仿人类的记忆分层，框架把智能体的记忆分成四种模块。它们的区别不在名字，而在**生命周期、存储方式和检索重点**。

| 记忆类型 | 对应的人类记忆 | 存什么 | 生命周期与容量 | 存储方案 |
|---|---|---|---|---|
| 工作记忆 Working Memory | 工作记忆 | 当前会话的上下文与临时信息 | 容量有限（默认 50 条）、有存活时间上限、会话结束即清理 | 纯内存，速度优先 |
| 情景记忆 Episodic Memory | 情景记忆 | 具体的交互事件、学习经历 | 长期保存，带完整时间与上下文 | SQLite + 向量库混合 |
| 语义记忆 Semantic Memory | 语义记忆 | 抽象知识、概念、规则、用户长期偏好 | 高度持久，是知识体系的核心 | 图数据库 + 向量库混合 |
| 感知记忆 Perceptual Memory | 感觉记忆的多模态延伸 | 图像、音频等非文本材料 | 按重要性和存储空间动态管理 | 按模态分离的多个向量集合 |

用几个例子把边界钉死，避免混淆：

- “用户刚才问了 Python 函数的问题”属于工作记忆——它是当下这轮对话的临时状态，会话结束就该走。
- “2024 年 3 月 15 日，用户完成了第一个 Python 项目”属于情景记忆——它是一个带时间戳的具体事件，将来要被“复盘”出来。
- “Python 是解释型、面向对象的编程语言”属于语义记忆——它是一条脱离具体时间也成立的知识。
- “用户上传了一张 Python 代码截图”属于感知记忆——承载信息的是图像这种模态。

材料反复强调的一条设计意图是：**分类型不是为了分类本身，而是为了让每一种信息都用最适合它的方式被存、被找、被清**。对话临时状态用内存换速度，事件用时间索引换可追溯，知识用图谱换关联推理，多模态用独立向量空间换跨模态检索能力。

### 3.2 四层结构，每层可替换

顺着类型往下看实现，整个记忆系统分成四层：

```
HelloAgents记忆系统
├── 基础设施层 (Infrastructure Layer)
│   ├── MemoryManager - 记忆管理器（统一调度和协调）
│   ├── MemoryItem - 记忆数据结构（标准化记忆项）
│   ├── MemoryConfig - 配置管理（系统参数设置）
│   └── BaseMemory - 记忆基类（通用接口定义）
├── 记忆类型层 (Memory Types Layer)
│   ├── WorkingMemory - 工作记忆（临时信息，TTL管理）
│   ├── EpisodicMemory - 情景记忆（具体事件，时间序列）
│   ├── SemanticMemory - 语义记忆（抽象知识，图谱关系）
│   └── PerceptualMemory - 感知记忆（多模态数据）
├── 存储后端层 (Storage Backend Layer)
│   ├── QdrantVectorStore - 向量存储（高性能语义检索）
│   ├── Neo4jGraphStore - 图存储（知识图谱管理）
│   └── SQLiteDocumentStore - 文档存储（结构化持久化）
└── 嵌入服务层 (Embedding Service Layer)
    ├── DashScopeEmbedding - 通义千问嵌入（云端API）
    ├── LocalTransformerEmbedding - 本地嵌入（离线部署）
    └── TFIDFEmbedding - TFIDF嵌入（轻量级兜底）
```

这几层各自解决什么问题，需要一并说清，因为后面的评分公式都建立在它们之上。

**基础设施层**是统一的接口和数据结构层。`MemoryManager` 是总调度——你只跟它打交道，它负责把请求分派给合适的记忆类型；`MemoryItem` 是标准化的一条记忆（内容、类型、重要性、时间戳、元数据这些字段装在里面）；`MemoryConfig` 放系统参数，比如工作记忆能存多少条。

**记忆类型层**是四种记忆各自的实现，每种都自己决定怎么存、怎么找。

**存储后端层**是三类数据库，对应三种不同的组织信息的方式：

- **向量数据库（Qdrant）**：把文本变成一串数字（向量），让“意思相近”的文本在数学上离得近，从而支持按语义检索。Qdrant 是一个开源的向量相似度搜索引擎与向量数据库。
- **图数据库（Neo4j）**：用“节点 + 关系 + 关系上的属性”来存知识，擅长沿着关系链推理，比如从“张三”走到“Python”再走到“机器学习”。
- **文档数据库（SQLite）**：轻量的本地结构化存储，负责元数据、时间、来源这类需要按条件精确筛选的字段。

为什么不能只用一个？因为三种检索问题的形状不同。“哪条记忆语义上最接近这句话”是向量的强项；“哪些事件发生在某个时间段、属于哪个会话”是结构化查询的强项；“这个概念和那个概念之间隔着几跳关系”是图数据库的强项。混着用，是把问题交给最擅长的工具。

**嵌入服务层**负责把文本变成向量。这里准备了三套方案并设了兜底顺序：优先云端 API（百炼平台），其次本地部署的小模型，最后是 TF-IDF 这种轻量算法。这个设计不炫技，纯粹为了“任何环境都能跑起来”。

### 3.3 记忆和 RAG 是两个工具，不是两个新物种

材料明确了实现方式：**不新增一种智能体类，而是把两种能力封装成工具**，通过工具注册表挂到已有的智能体上。

```python
from hello_agents import SimpleAgent, HelloAgentsLLM, ToolRegistry
from hello_agents.tools import MemoryTool, RAGTool

llm = HelloAgentsLLM()
tool_registry = ToolRegistry()
tool_registry.register_tool(MemoryTool(user_id="user123"))
tool_registry.register_tool(RAGTool(knowledge_base_path="./knowledge_base"))

agent = SimpleAgent(
    name="智能助手",
    llm=llm,
    system_prompt="你是一个有记忆和知识检索能力的AI助手",
    tool_registry=tool_registry
)
```

这段代码的角色划分很清楚：`llm` 是决策大脑，`ToolRegistry` 是工具登记处，`MemoryTool` 负责“记住和回忆”，`RAGTool` 负责“从知识库查资料”，`SimpleAgent` 负责在需要时调用它们。

这样设计的好处有两层。第一层是复用：同一个 Agent 类加上不同工具，就得到不同能力的助手，不需要为了记忆或检索另写一套智能体逻辑。第二层是解耦：记忆库和知识库各自独立演进，换嵌入模型、换数据库都不影响上层的循环与调度。

值得单独指出的是分工差异：`memory_tool` 管对话过程中产生的交互信息，`rag_tool` 管用户提供的外部知识库，而且后者可以把重要的检索结果写进记忆系统。两者不是竞争关系，是“经历”和“资料”的关系。

## 4. 记忆的生命周期：一次完整的存取过程

### 4.1 从认知五阶段到五个操作

前面那五个认知阶段，落到接口上就是五类操作：

| 认知阶段 | 接口操作 | 做什么 | 关键参数 |
|---|---|---|---|
| 编码 + 存储 | `add` | 写入一条记忆，附上类型、重要性、上下文 | `content`、`memory_type`、`importance`、`metadata` |
| 检索 | `search` | 按查询找最相关的记忆 | `query`、`limit`、`memory_types`、`min_importance` |
| 整合 | `consolidate` | 把重要的短期记忆提升为长期记忆 | `from_type`、`to_type`、`importance_threshold` |
| 遗忘 | `forget` | 按策略删除低价值记忆 | `strategy`、`threshold`、`max_age_days` |
| 概览 | `summary` / `stats` | 看记忆系统的整体状态 | `limit` |

这些操作统一收在一个 `execute` 入口里：

```python
def execute(self, action: str, **kwargs) -> str:
    """执行记忆操作

    支持的操作：
    - add: 添加记忆（支持4种类型: working/episodic/semantic/perceptual）
    - search: 搜索记忆
    - summary: 获取记忆摘要
    - stats: 获取统计信息
    - update: 更新记忆
    - remove: 删除记忆
    - forget: 遗忘记忆（多种策略）
    - consolidate: 整合记忆（短期→长期）
    - clear_all: 清空所有记忆
    """

    if action == "add":
        return self._add_memory(**kwargs)
    elif action == "search":
        return self._search_memory(**kwargs)
    elif action == "summary":
        return self._get_summary(**kwargs)
    # ... 其他操作
```

这段代码的角色是“总台客服”：所有请求都从这一个窗口进来，用 `action` 说明要办哪件事，用 `**kwargs` 把这件事需要的参数一并带上。`**kwargs` 的意思是“按需传入的任意命名参数”，所以添加记忆和搜索记忆可以用同一个入口而各带各的参数。

这样设计解决了两个实际问题：智能体只需要学会一个工具的调用方式，不用记住五套接口；新增一种操作时，上层调用方式不变。

### 4.2 add：写入时就要想好将来怎么找

写入看似最简单，其实是整套系统里最重要的决策点。因为**检索的质量上限，在你写入的那一刻就定下来了**。

```python
def _add_memory(
    self,
    content: str = "",
    memory_type: str = "working",
    importance: float = 0.5,
    file_path: str = None,
    modality: str = None,
    **metadata
) -> str:
    """添加记忆"""
    try:
        # 确保会话ID存在
        if self.current_session_id is None:
            self.current_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # 感知记忆文件支持
        if memory_type == "perceptual" and file_path:
            inferred = modality or self._infer_modality(file_path)
            metadata.setdefault("modality", inferred)
            metadata.setdefault("raw_data", file_path)

        # 添加会话信息到元数据
        metadata.update({
            "session_id": self.current_session_id,
            "timestamp": datetime.now().isoformat()
        })

        memory_id = self.memory_manager.add_memory(
            content=content,
            memory_type=memory_type,
            importance=importance,
            metadata=metadata,
            auto_classify=False
        )

        return f"✅ 记忆已添加 (ID: {memory_id[:8]}...)"
    except Exception as e:
        return f"❌ 添加记忆失败: {str(e)}"
```

按执行顺序读一遍：先检查当前有没有会话编号，没有就按时间生成一个（`session_20240315_143000` 这样的形式），这样每条记忆都知道自己属于哪次会话；如果这条记忆是感知类并且带了文件，就从文件名推断模态（是图还是音频）并把原始文件路径一并记下；最后给所有记忆补充会话编号和时间戳，交给管理器写入。

三个细节各有各的用处：

- **会话编号**让“这个用户这次学习都干了什么”变成一次可查询的筛选，而不是靠时间猜。
- **时间戳**是后面时间衰减评分的输入，也是“最近发生了什么”这类问题的唯一依据。
- **重要性 `importance`** 取值范围 0.0 到 1.0，默认 0.5。它不做筛选，只做加权；系统靠这个数值区分“随口一句”和“关键事实”。

四种类型在调用时的样子：

```python
# 1. 工作记忆 - 临时信息，容量有限
memory_tool.run("add",
    content="用户刚才问了关于Python函数的问题",
    memory_type="working",
    importance=0.6
)

# 2. 情景记忆 - 具体事件和经历
memory_tool.run("add",
    content="2024年3月15日，用户张三完成了第一个Python项目",
    memory_type="episodic",
    importance=0.8,
    event_type="milestone",
    location="在线学习平台"
)

# 3. 语义记忆 - 抽象知识和概念
memory_tool.run("add",
    content="Python是一种解释型、面向对象的编程语言",
    memory_type="semantic",
    importance=0.9,
    knowledge_type="factual"
)

# 4. 感知记忆 - 多模态信息
memory_tool.run("add",
    content="用户上传了一张Python代码截图，包含函数定义",
    memory_type="perceptual",
    importance=0.7,
    modality="image",
    file_path="./uploads/code_screenshot.png"
)
```

注意每条额外带的字段：情景记忆带 `event_type` 和 `location`，语义记忆带 `knowledge_type`，感知记忆带 `modality` 和文件路径。这些字段就是“将来筛选时的抓手”——想找“所有里程碑事件”比想找“所有提到里程碑的文字”可靠得多。

### 4.3 search：相关性不是唯一标准

检索做的事比“找相似”复杂。它要在大量记忆里，同时权衡意思是否接近、是否够新、是否够重要。

```python
def _search_memory(
    self,
    query: str,
    limit: int = 5,
    memory_types: List[str] = None,
    memory_type: str = None,
    min_importance: float = 0.1
) -> str:
    """搜索记忆"""
    try:
        # 参数标准化处理
        if memory_type and not memory_types:
            memory_types = [memory_type]

        results = self.memory_manager.retrieve_memories(
            query=query,
            limit=limit,
            memory_types=memory_types,
            min_importance=min_importance
        )

        if not results:
            return f"🔍 未找到与 '{query}' 相关的记忆"
        # ... 格式化输出
```

这段代码里有两个值得学的接口设计。一个是 `memory_type` 和 `memory_types` 同时接受：用户想说“只搜情景记忆”就说单数，想说“情景和语义一起搜”就用复数，系统在内部统一成一种形式，不让调用方迁就实现。另一个是 `min_importance` 默认 0.1，相当于一道质量闸门——低于这个重要性的记忆不进入候选，避免“搜出来一堆垃圾”。

三种调用方式对应三种典型需求：

```python
# 基础搜索
result = memory_tool.execute("search", query="Python编程", limit=5)

# 指定记忆类型搜索
result = memory_tool.execute("search",
    query="学习进度",
    memory_type="episodic",
    limit=3
)

# 多类型搜索
result = memory_tool.execute("search",
    query="函数定义",
    memory_types=["semantic", "episodic"],
    min_importance=0.5
)
```

### 4.4 forget：遗忘是功能，不是缺陷

把遗忘当成功能的系统不多，但这是材料里最有认知科学味道的设计。

```python
def _forget(self, strategy: str = "importance_based", threshold: float = 0.1, max_age_days: int = 30) -> str:
    """遗忘记忆（支持多种策略）"""
    try:
        count = self.memory_manager.forget_memories(
            strategy=strategy,
            threshold=threshold,
            max_age_days=max_age_days
        )
        return f"🧹 已遗忘 {count} 条记忆（策略: {strategy}）"
    except Exception as e:
        return f"❌ 遗忘记忆失败: {str(e)}"
```

三种策略针对三种不同的“该清理”：

```python
# 1. 基于重要性的遗忘 - 删除重要性低于阈值的记忆
memory_tool.execute("forget",
    strategy="importance_based",
    threshold=0.2
)

# 2. 基于时间的遗忘 - 删除超过指定天数的记忆
memory_tool.execute("forget",
    strategy="time_based",
    max_age_days=30
)

# 3. 基于容量的遗忘 - 当记忆数量超限时删除最不重要的
memory_tool.execute("forget",
    strategy="capacity_based",
    threshold=0.3
)
```

三条策略的差异在“判定依据”：重要性策略问“这条值不值得留”，时间策略问“这条还新不新”，容量策略问“空间不够时先扔谁”。它们可以组合使用——日常用重要性清理噪声，定期用时间清理过时信息，容量逼近上限时用容量策略兜底。

为什么必须遗忘？三个理由都很实际：**检索精度**会随噪声增加而下降，太多低质量记忆会挤占返回名额；**成本**会随数据量上升，无论是存储还是每次检索的计算；**准确性**会随时间下降，过期的偏好和事实留在库里，反而会引导模型给出错误答案。

### 4.5 consolidate：短期经验如何变成长期知识

```python
def _consolidate(self, from_type: str = "working", to_type: str = "episodic", importance_threshold: float = 0.7) -> str:
    """整合记忆（将重要的短期记忆提升为长期记忆）"""
    try:
        count = self.memory_manager.consolidate_memories(
            from_type=from_type,
            to_type=to_type,
            importance_threshold=importance_threshold,
        )
        return f"🔄 已整合 {count} 条记忆为长期记忆（{from_type} → {to_type}，阈值={importance_threshold}）"
    except Exception as e:
        return f"❌ 整合记忆失败: {str(e)}"
```

默认参数已经把设计意图写清楚了：**只把重要性超过 0.7 的工作记忆提升为情景记忆**。0.7 这个门槛的作用是“只留真正重要的”，避免把日常闲聊也搬进长期存储。

整合可以多段进行：

```python
# 将重要的工作记忆转为情景记忆
memory_tool.execute("consolidate",
    from_type="working",
    to_type="episodic",
    importance_threshold=0.7
)

# 将重要的情景记忆转为语义记忆
memory_tool.execute("consolidate",
    from_type="episodic",
    to_type="semantic",
    importance_threshold=0.8
)
```

第二段的方向值得多想一步：**从“发生过的事”提炼出“成立的规律”**。情景记忆存的是“3 月 15 日用户做完了第一个项目”，语义记忆存的是“这个用户偏好动手实践的学习方式”。前者是事实，后者是知识；前者的价值在回顾，后者的价值在指导未来。人类学习正是这么发生的。

整个过程不需要用户指定哪几条记忆该被提升，系统自己按重要性阈值筛。这是自动化设计的关键一点：**让用户表达意图（把重要的留下来），把判断交给系统**。

### 4.6 分层：谁负责接口，谁负责逻辑

最后看一次结构。工具类负责对外接口，管理器负责核心逻辑：

```python
class MemoryTool(Tool):
    """记忆工具 - 为Agent提供记忆功能"""

    def __init__(
        self,
        user_id: str = "default_user",
        memory_config: MemoryConfig = None,
        memory_types: List[str] = None
    ):
        super().__init__(
            name="memory",
            description="记忆工具 - 可以存储和检索对话历史、知识和经验"
        )

        self.memory_config = memory_config or MemoryConfig()
        self.memory_types = memory_types or ["working", "episodic", "semantic"]

        self.memory_manager = MemoryManager(
            config=self.memory_config,
            user_id=user_id,
            enable_working="working" in self.memory_types,
            enable_episodic="episodic" in self.memory_types,
            enable_semantic="semantic" in self.memory_types,
            enable_perceptual="perceptual" in self.memory_types
        )
```

`MemoryTool` 做的事：接住调用、校验和整理参数、把结果包装成人能读的文字。`MemoryManager` 做的事：按启用清单创建对应的记忆模块，把请求转发给正确的那个。

注意默认启用的三种类型是工作、情景、语义，感知记忆默认关闭。这是资源考量：感知记忆要额外加载图像和音频的编码模型、维护独立的向量集合，只有真正需要处理多模态内容时才值得打开。这种“默认够用、按需扩展”的取舍，是工具类设计里很常见的一条经验。

## 5. 四种记忆的检索内核

前面讲的是接口，这一节讲每种记忆内部怎么算“谁更相关”。四种记忆的评分公式不一样，这不是随意设定，而是由各自要回答的问题决定的。

### 5.1 工作记忆：词法相似 + 时间衰减 + 重要性

工作记忆用纯内存存储，配一个存活时间上限（TTL，Time To Live，指一条数据从写入起最多保留多久），到点自动清理。

```python
class WorkingMemory:
    """工作记忆实现
    特点：
    - 容量有限（默认50条）+ TTL自动清理
    - 纯内存存储，访问速度极快
    - 组合词法检索：TF-IDF 词项权重相似度 + 关键词匹配
    """

    def __init__(self, config: MemoryConfig):
        self.max_capacity = config.working_memory_capacity or 50
        self.max_age_minutes = config.working_memory_ttl or 60
        self.memories = []

    def add(self, memory_item: MemoryItem) -> str:
        """添加工作记忆"""
        self._expire_old_memories()  # 过期清理

        if len(self.memories) >= self.max_capacity:
            self._remove_lowest_priority_memory()  # 容量管理

        self.memories.append(memory_item)
        return memory_item.id
```

添加动作里已经内置了两道控制：先清掉过期的，再看容量够不够，不够就扔掉优先级最低的一条。这意味着**容量从来不会溢出，代价是旧信息会被主动放弃**——这正好对应人类工作记忆“容量有限、自动覆盖”的特性。

检索部分的评分是三个因子相乘：

```python
    def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
        """组合词法检索：TF-IDF 词项权重相似度 + 关键词匹配"""
        self._expire_old_memories()

        # 计算 TF-IDF 词项权重相似度
        vector_scores = self._try_tfidf_search(query)

        scored_memories = []
        for memory in self.memories:
            vector_score = vector_scores.get(memory.id, 0.0)
            keyword_score = self._calculate_keyword_score(query, memory.content)

            # 混合评分
            base_relevance = vector_score * 0.7 + keyword_score * 0.3 if vector_score > 0 else keyword_score
            time_decay = self._calculate_time_decay(memory.timestamp)
            importance_weight = 0.8 + (memory.importance * 0.4)

            final_score = base_relevance * time_decay * importance_weight
            if final_score > 0:
                scored_memories.append((final_score, memory))

        scored_memories.sort(key=lambda x: x[0], reverse=True)
        return [memory for _, memory in scored_memories[:limit]]
```

评分公式是：**`(相关性 × 时间衰减) × (0.8 + 重要性 × 0.4)`**。三个因子的分工需要逐个说清：

- **相关性 `base_relevance`**：主因子。它由两部分组成——TF-IDF 算出的词法相似度占 0.7，关键词匹配得分占 0.3；如果 TF-IDF 没给出有效得分，就退回只用关键词得分。
- **时间衰减 `time_decay`**：越接近现在，值越大。工作记忆是“当下”的容器，昨天的话不该和刚才的话等权。
- **重要性权重**：范围落在 0.8 到 1.2 之间（把 `importance` 从 0 到 1 代进去即得）。它的作用是微调，不是主导——重要但与当前问题无关的内容，不该因为重要就冒到最前面。

这里有一个术语陷阱必须提前拦掉：**TF-IDF 不是语义检索**。它把文本拆成词项、按“这个词在这条文本里出现得多不多、在整个语料里稀不稀罕”给每个词打分，最后得到一个**稀疏词项向量**——绝大多数位置是 0，只有出现过的词有值。它擅长字面重合，不理解“前端工程师”和“React 开发者”是同义表述。框架在这里用 TF-IDF 是因为工作记忆只需要快速处理当前会话的少量文本，语义精度不是首要目标；而真正需要语义理解的语义记忆和 RAG，用的是稠密嵌入。

### 5.2 情景记忆：回答“什么时候发生了什么”

情景记忆的存在理由很具体：它要能回答“上次我们做到哪了”“我三个月前问过什么”。这类问题既需要语义相关，也需要时间正确。

它用 SQLite + 向量库混合存储：SQLite 存结构化字段（会话编号、时间、事件类型）负责精确筛选，向量库存内容的语义表示负责相似检索。

```python
class EpisodicMemory:
    """情景记忆实现
    特点：
    - SQLite+Qdrant混合存储架构
    - 支持时间序列和会话级检索
    - 结构化过滤 + 语义向量检索
    """

    def __init__(self, config: MemoryConfig):
        self.doc_store = SQLiteDocumentStore(config.database_path)
        self.vector_store = QdrantVectorStore(config.qdrant_url, config.qdrant_api_key)
        self.embedder = create_embedding_model_with_fallback()
        self.sessions = {}  # 会话索引

    def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
        """混合检索：结构化过滤 + 语义向量检索"""
        # 1. 结构化预过滤（时间范围、重要性等）
        candidate_ids = self._structured_filter(**kwargs)

        # 2. 向量语义检索
        hits = self._vector_search(query, limit * 5, kwargs.get("user_id"))

        # 3. 综合评分与排序
        results = []
        for hit in hits:
            if self._should_include(hit, candidate_ids, kwargs):
                score = self._calculate_episode_score(hit)
                memory_item = self._create_memory_item(hit)
                results.append((score, memory_item))

        results.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in results[:limit]]
```

检索的顺序值得注意：**先用结构化条件把范围缩小，再做语义检索**。这个顺序不是随意的——结构化筛选（“只要这个会话的”“只要最近 30 天的”）速度快、代价低，先做能大幅减少后面要计算的向量数量；反过来先做向量检索，就要在全库里算相似度再过滤，浪费算力。

还有一个细节：向量检索取的是 `limit * 5` 条候选，最后才返回 `limit` 条。这是“多取候补再精选”的通用做法——因为最终排序要综合考虑时间和重要性，光靠向量相似度选出的前几名，未必是最终要的前几名。

评分公式：

```python
    def _calculate_episode_score(self, hit) -> float:
        """情景记忆评分算法"""
        vec_score = float(hit.get("score", 0.0))
        recency_score = self._calculate_recency(hit["metadata"]["timestamp"])
        importance = hit["metadata"].get("importance", 0.5)

        # 评分公式：(向量相似度 × 0.8 + 时间近因性 × 0.2) × 重要性权重
        base_relevance = vec_score * 0.8 + recency_score * 0.2
        importance_weight = 0.8 + (importance * 0.4)

        return base_relevance * importance_weight
```

也就是 **`(向量相似度 × 0.8 + 时间近因性 × 0.2) × (0.8 + 重要性 × 0.4)`**。相比工作记忆，这里多了一个语义相似度因子，并把 20% 的权重留给了时间。

为什么是 0.8 和 0.2 而不是五五开？因为情景记忆首先要回答“我记得的这件事”而不是“最近发生的所有事”。**如果时间权重过高，历史里最有价值的那次关键对话会被一堆刚刚发生的寒暄挤掉**；如果时间权重过低，“上次我们做到哪了”就会翻出很久以前的陈旧记录。0.2 是一个“能影响排序但不主导排序”的量级。

### 5.3 语义记忆：向量检索管相似，图检索管关联

语义记忆是最复杂的一层，因为它要处理的不只是“内容相似”，还有“概念之间的关系”。

```python
class SemanticMemory(BaseMemory):
    """语义记忆实现

    特点：
    - 使用HuggingFace中文预训练模型进行文本嵌入
    - 向量检索进行快速相似度匹配
    - 知识图谱存储实体和关系
    - 混合检索策略：向量+图+语义推理
    """

    def __init__(self, config: MemoryConfig, storage_backend=None):
        super().__init__(config, storage_backend)

        # 嵌入模型（统一提供）
        self.embedding_model = get_text_embedder()

        # 专业数据库存储
        self.vector_store = QdrantConnectionManager.get_instance(**qdrant_config)
        self.graph_store = Neo4jGraphStore(**neo4j_config)

        # 实体和关系缓存
        self.entities: Dict[str, Entity] = {}
        self.relations: List[Relation] = []

        # NLP处理器（支持中英文）
        self.nlp = self._init_nlp()
```

这里出现了两个需要解释的角色。**实体（Entity）**是知识图谱里的一个点，比如“张三”“Python”“机器学习”；**关系（Relation）**是两个点之间的连线，比如“张三 — 学习 — Python”。把一句话拆成（实体，关系，实体）这样的结构，就是**知识图谱**的基本做法。

写入时的流程把这个转换讲得很清楚：

```python
def add(self, memory_item: MemoryItem) -> str:
    """添加语义记忆"""
    # 1. 生成文本嵌入
    embedding = self.embedding_model.encode(memory_item.content)

    # 2. 提取实体和关系
    entities = self._extract_entities(memory_item.content)
    relations = self._extract_relations(memory_item.content, entities)

    # 3. 存储到Neo4j图数据库
    for entity in entities:
        self._add_entity_to_graph(entity, memory_item)

    for relation in relations:
        self._add_relation_to_graph(relation, memory_item)

    # 4. 存储到Qdrant向量数据库
    metadata = {
        "memory_id": memory_item.id,
        "entities": [e.entity_id for e in entities],
        "entity_count": len(entities),
        "relation_count": len(relations)
    }

    self.vector_store.add_vectors(
        vectors=[embedding.tolist()],
        metadata=[metadata],
        ids=[memory_item.id]
    )
```

一条记忆被写了两遍，但两遍不是重复：

- 写进**向量库**的是整句话的语义指纹，用来支持“这句话和那个问题像不像”。
- 写进**图库**的是这句话拆解出的点和线，用来支持“从张三出发，能不能走到机器学习”这类多跳推理。

这就解释了为什么语义记忆要用两个数据库：**它们回答的是两种不同的问题**。用户问“我学过哪些编程语言”，向量检索可能因为句子表述差异而漏掉；但如果图里已经建了“用户 — 学过 — Python”这样的关系，遍历一遍就能找出全部。

检索时两条路并行，然后合并：

```python
def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
    """检索语义记忆"""
    # 1. 向量检索
    vector_results = self._vector_search(query, limit * 2, user_id)

    # 2. 图检索
    graph_results = self._graph_search(query, limit * 2, user_id)

    # 3. 混合排序
    combined_results = self._combine_and_rank_results(
        vector_results, graph_results, query, limit
    )

    return combined_results[:limit]
```

合并时的评分规则：

```python
def _combine_and_rank_results(self, vector_results, graph_results, query, limit):
    """混合排序结果"""
    combined = {}

    # 合并向量和图检索结果
    for result in vector_results:
        combined[result["memory_id"]] = {
            **result,
            "vector_score": result.get("score", 0.0),
            "graph_score": 0.0
        }

    for result in graph_results:
        memory_id = result["memory_id"]
        if memory_id in combined:
            combined[memory_id]["graph_score"] = result.get("similarity", 0.0)
        else:
            combined[memory_id] = {
                **result,
                "vector_score": 0.0,
                "graph_score": result.get("similarity", 0.0)
            }

    # 计算混合分数
    for memory_id, result in combined.items():
        vector_score = result["vector_score"]
        graph_score = result["graph_score"]
        importance = result.get("importance", 0.5)

        # 基础相似度得分
        base_relevance = vector_score * 0.7 + graph_score * 0.3

        # 重要性权重 [0.8, 1.2]
        importance_weight = 0.8 + (importance * 0.4)

        # 最终得分：相似度 * 重要性权重
        combined_score = base_relevance * importance_weight
        result["combined_score"] = combined_score

    # 排序并返回
    sorted_results = sorted(
        combined.values(),
        key=lambda x: x["combined_score"],
        reverse=True
    )

    return sorted_results[:limit]
```

评分公式：**`(向量相似度 × 0.7 + 图相似度 × 0.3) × (0.8 + 重要性 × 0.4)`**。

三个权重背后有明确的意图：

- **向量 0.7，图 0.3**：语义相似度是主线，关系推理做补充。一个概念出现的地方，通常首先应该由“意思接近”找到；图的价值在于找出那些字面不相似、但通过关系链相关的记忆。
- **图检索不单独决定结果**：即使一条记忆只在图检索里出现（`vector_score` 为 0），它依然能进入排序，因为融合逻辑会把两条来源的结果合并后再算分。这保证了关系推理的发现不会被向量检索漏掉。
- **重要性权重限制在 0.8 到 1.2**：这是一个刻意的窄区间。如果让重要性权重更大，排序就会被“重要但跑题”的内容带偏。**相关性的排序应该由相关性主导，重要性只做微调**——这条原则在工作记忆、情景记忆、语义记忆里是一致的。

### 5.4 感知记忆：按模态分家，再谈融合

感知记忆要处理文本、图像、音频三类完全不同的东西。它做的第一个决定很关键：**为每种模态建独立的向量集合**。

```python
class PerceptualMemory(BaseMemory):
    """感知记忆实现

    特点：
    - 支持多模态数据（文本、图像、音频等）
    - 跨模态相似性搜索
    - 感知数据的语义理解
    """

    def __init__(self, config: MemoryConfig, storage_backend=None):
        super().__init__(config, storage_backend)

        # 多模态编码器
        self.text_embedder = get_text_embedder()
        self._clip_model = self._init_clip_model()  # 图像编码
        self._clap_model = self._init_clap_model()  # 音频编码

        # 按模态分离的向量存储
        self.vector_stores = {
            "text": QdrantConnectionManager.get_instance(
                collection_name="perceptual_text",
                vector_size=self.vector_dim
            ),
            "image": QdrantConnectionManager.get_instance(
                collection_name="perceptual_image",
                vector_size=self._image_dim
            ),
            "audio": QdrantConnectionManager.get_instance(
                collection_name="perceptual_audio",
                vector_size=self._audio_dim
            )
        }
```

为什么要分家？因为**不同模态的向量维度不一样**。文本嵌入可能输出 384 维，图像编码可能输出 512 维，音频又是另一个数。如果把三种向量塞进同一个集合，维度和含义都对不上，比较就失去意义。分开存，每种模态用自己专业的编码器，各自在匹配的空间里做检索。

检索时先算向量相似度，再融合时间和重要性：

```python
def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
    """检索感知记忆（可筛模态；同模态向量检索+时间/重要性融合）"""
    user_id = kwargs.get("user_id")
    target_modality = kwargs.get("target_modality")
    query_modality = kwargs.get("query_modality", target_modality or "text")

    # 同模态向量检索
    try:
        query_vector = self._encode_data(query, query_modality)
        store = self._get_vector_store_for_modality(target_modality or query_modality)

        where = {"memory_type": "perceptual"}
        if user_id:
            where["user_id"] = user_id
        if target_modality:
            where["modality"] = target_modality

        hits = store.search_similar(
            query_vector=query_vector,
            limit=max(limit * 5, 20),
            where=where
        )
    except Exception:
        hits = []

    # 融合排序（向量相似度 + 时间近因性 + 重要性权重）
    results = []
    for hit in hits:
        vector_score = float(hit.get("score", 0.0))
        recency_score = self._calculate_recency_score(hit["metadata"]["timestamp"])
        importance = hit["metadata"].get("importance", 0.5)

        # 评分算法
        base_relevance = vector_score * 0.8 + recency_score * 0.2
        importance_weight = 0.8 + (importance * 0.4)
        combined_score = base_relevance * importance_weight

        results.append((combined_score, self._create_memory_item(hit)))

    results.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in results[:limit]]
```

评分公式是 **`(向量相似度 × 0.8 + 时间近因性 × 0.2) × (0.8 + 重要性 × 0.4)`**，与情景记忆同构。原因也清楚：感知记忆同样要回答“最近上传的那张图”，时间需要参与但不主导。

时间近因性的算法在这一层写得很明确，它用了指数衰减：

```python
def _calculate_recency_score(self, timestamp: str) -> float:
    """计算时间近因性得分"""
    try:
        memory_time = datetime.fromisoformat(timestamp)
        current_time = datetime.now()
        age_hours = (current_time - memory_time).total_seconds() / 3600

        # 指数衰减：24小时内保持高分，之后逐渐衰减
        decay_factor = 0.1  # 衰减系数
        recency_score = math.exp(-decay_factor * age_hours / 24)

        return max(0.1, recency_score)  # 最低保持0.1的基础分数
    except Exception:
        return 0.5  # 默认中等分数
```

这段计算按顺序做四件事：算出这条记忆是几小时前产生的；套入指数衰减函数，得到一个随时间下降但不会掉到 0 的分数；用 `max(0.1, ...)` 设置下限，保证再旧的记忆也保留一点基础分，不至于彻底消失在候选人之外；如果时间戳格式有问题，则返回 0.5 这个中间值，避免因为一条脏数据让整个检索失败。

这个衰减形状模拟的正是遗忘曲线：**刚发生的事权重高，越久远衰减越慢，但永不为零**。这不是数学上的必要选择，而是设计上的价值判断——旧信息不该被清零，它只是需要更强的语义相关性才能被选中。

对比四种记忆的评分公式，可以看到一条清晰的设计逻辑：**每种记忆都在回答自己那一类问题，权重分配就是对这个问题的回答**。工作记忆问“刚才说了什么”，所以时间衰减是乘法因子；情景记忆问“那件事是什么时候的”，所以时间近因性占 20%；语义记忆问“这个概念和什么相关”，所以图检索占 30%；感知记忆问“最近上传了什么”，所以时间占 20% 且带下限。

## 6. RAG 系统：让回答有据可查

### 6.1 三个词拆开看

检索增强生成（Retrieval-Augmented Generation，RAG）这个名字本身就是三个动作的缩写，拆开就懂了：

- **检索（Retrieval）**：从知识库里找出与问题相关的内容。
- **增强（Augmentation）**：把找出的内容融进提示词，为模型补充依据。
- **生成（Generation）**：模型基于这些依据输出答案。

关键在顺序：**先查，后说**。这跟“把知识塞进模型参数里”是两条完全不同的路线，后面会专门辨析。

### 6.2 三阶段发展的主线

RAG 不是一夜之间长成现在的样子，它经历了三个阶段，每个阶段都在解决上一阶段的短板：

| 阶段 | 时期 | 检索方式 | 生成方式 | 主要局限 |
|---|---|---|---|---|
| 朴素 RAG（Naive RAG） | 2020–2021 | 关键词匹配算法，如 `TF-IDF`、`BM25`，靠字面重合评估相关性 | 把检索到的文档原样拼进提示词 | 无法理解语义相似，换个说法就搜不到 |
| 高级 RAG（Advanced RAG） | 2022–2023 | 转向稠密嵌入的语义检索，文本转成高维向量按语义匹配 | 引入查询重写、文档分块、重排序等优化 | 单一检索路径，遇到模糊或专业查询仍会漏 |
| 模块化 RAG（Modular RAG） | 2023 至今 | 混合检索、多查询扩展、假设性文档嵌入 | 思维链推理、自我反思与修正 | 系统复杂度显著上升，需要按场景取舍 |

三个阶段的分水岭在**检索方式**：

**关键词检索**（第一阶段的 `TF-IDF`、`BM25`）算的是词的重合。它有一个明显的好处——精确，你搜“BM25”就一定能找到写着“BM25”的文档；也有一个明显的坏处——不懂同义，你搜“怎么选检索算法”就找不到写着“检索方案选型”的文档。`BM25` 是这类算法里最经典的一个，它在词频统计的基础上加入了文档长度归一化等修正，至今仍是很多检索系统的基线。

**稠密嵌入检索**（第二阶段）换了一条路：把整段文本映射成一个高维向量，两个向量在空间里的方向越接近，就认为语义越相似。这里“稠密”是相对“稀疏”说的：TF-IDF 产生的向量里绝大部分位置是 0（因为一篇文章只用到了词汇表里的一小部分词），而嵌入模型产生的向量几乎每个位置都有值，稠密地承载了语义信息。它是 RAG 从“搜字面”跃迁到“搜意思”的关键。

**混合检索**（第三阶段）不二选一，而是让两种方式各司其职。这也是工程上的常见规律：新方法不是取代旧方法，而是补上旧方法的缺口。

### 6.3 两个阶段，六个动作

一个完整的 RAG 应用分成两个阶段：

**数据准备阶段**（做事之前先把资料整理好）：

1. **数据提取**：把 PDF、Word、Excel、图片、音频等各种格式的原始材料读出来。
2. **文本分割**：把长文档切成大小合适的片段。
3. **向量化**：把每个片段转成向量，连同原文一起存进数据库。

**应用阶段**（用户提问时实时发生）：

4. **提问**：接收用户的问题。
5. **检索**：从数据库里找出最相关的片段。
6. **注入 Prompt + 生成**：把片段和问题一起交给模型，生成答案。

六个动作里，最容易被低估的是**第 2 步文本分割**。切得好不好，直接决定了检索能不能命中：切太长，一个片段里混着好几个话题，向量被稀释成一个“什么都不太像”的平均值；切太短，一句话被拆断，关键信息丢失。这一章的框架花了相当篇幅在这个环节上，值得细看。

## 7. RAG 的工程实现：从任意文档到可检索的向量库

RAG 系统的整体架构材料概括为“**五层七步**”：

```
用户层：RAGTool统一接口
  ↓
应用层：智能问答、搜索、管理
  ↓
处理层：文档解析、分块、向量化
  ↓
存储层：向量数据库、文档存储
  ↓
基础层：嵌入模型、LLM、数据库
```

分层的意义是**每一层都可以独立替换而不影响其他层**。比如把嵌入模型从本地小模型换成云端 API，上层业务逻辑一行都不用改。整条流水线是：

```
任意格式文档 → MarkItDown转换 → Markdown文本 → 智能分块 → 向量化 → 存储检索
```

### 7.1 第一步：把任意格式统一成 Markdown

这一步的策略很聪明：**不针对每种格式分别写处理逻辑，而是先把所有格式翻译成同一种语言**。

```python
def _convert_to_markdown(path: str) -> str:
    """
    Universal document reader using MarkItDown with enhanced PDF processing.
    核心功能：将任意格式文档转换为Markdown文本

    支持格式：
    - 文档：PDF、Word、Excel、PowerPoint
    - 图像：JPG、PNG、GIF（通过OCR）
    - 音频：MP3、WAV、M4A（通过转录）
    - 文本：TXT、CSV、JSON、XML、HTML
    - 代码：Python、JavaScript、Java等
    """
    if not os.path.exists(path):
        return ""

    # 对PDF文件使用增强处理
    ext = (os.path.splitext(path)[1] or '').lower()
    if ext == '.pdf':
        return _enhanced_pdf_processing(path)

    # 其他格式使用MarkItDown统一转换
    md_instance = _get_markitdown_instance()
    if md_instance is None:
        return _fallback_text_reader(path)

    try:
        result = md_instance.convert(path)
        markdown_text = getattr(result, "text_content", None)
        if isinstance(markdown_text, str) and markdown_text.strip():
            print(f"[RAG] MarkItDown转换成功: {path} -> {len(markdown_text)} chars Markdown")
            return markdown_text
        return ""
    except Exception as e:
        print(f"[WARNING] MarkItDown转换失败 {path}: {e}")
        return _fallback_text_reader(path)
```

这段代码的角色是“统一的翻译官”。它按顺序做判断：文件不存在就直接返回空，避免后面报错；如果扩展名是 `.pdf`，走专门增强的 PDF 处理路径；否则交给 MarkItDown 统一转换；如果 MarkItDown 不可用或转换失败，退回到最朴素的纯文本读取。`getattr(result, "text_content", None)` 的意思是“从转换结果里取 `text_content` 这个字段，如果没有就给我空”，这是一种防御性写法。

MarkItDown 是微软开源的轻量级 Python 工具，专门把各类文件转成 Markdown，供大语言模型和文本分析流程使用。它支持 PDF、PowerPoint、Word、Excel、图片（OCR 与 EXIF 元数据）、音频（语音转录）、HTML、CSV/JSON/XML、ZIP、EPUB 等。

为什么选 Markdown 当统一格式，而不是统一成纯文本？因为 **Markdown 保留了结构**。标题层级、列表、表格、链接都被保留下来，而结构正是下一步分块的依据。转成纯文本，这些线索就全丢了。

### 7.2 第二步：按结构切，不按字数切

分块是 RAG 里最讲究的一步。主流做法是按固定字数机械切分，这一章的做法不同：**利用 Markdown 的标题层次切，保证语义完整**。

```python
def _split_paragraphs_with_headings(text: str) -> List[Dict]:
    """根据标题层次分割段落，保持语义完整性"""
    lines = text.splitlines()
    heading_stack: List[str] = []
    paragraphs: List[Dict] = []
    buf: List[str] = []
    char_pos = 0

    def flush_buf(end_pos: int):
        if not buf:
            return
        content = "\n".join(buf).strip()
        if not content:
            return
        paragraphs.append({
            "content": content,
            "heading_path": " > ".join(heading_stack) if heading_stack else None,
            "start": max(0, end_pos - len(content)),
            "end": end_pos,
        })

    for ln in lines:
        raw = ln
        if raw.strip().startswith("#"):
            # 处理标题行
            flush_buf(char_pos)
            level = len(raw) - len(raw.lstrip('#'))
            title = raw.lstrip('#').strip()

            if level <= 0:
                level = 1
            if level <= len(heading_stack):
                heading_stack = heading_stack[:level-1]
            heading_stack.append(title)

            char_pos += len(raw) + 1
            continue

        # 段落内容累积
        if raw.strip() == "":
            flush_buf(char_pos)
            buf = []
        else:
            buf.append(raw)
        char_pos += len(raw) + 1

    flush_buf(char_pos)
    return paragraphs
```

这段代码的角色是“按大纲读文章的人”。它逐行扫过去，维护一个 `heading_stack`（标题栈）：遇到 `#` 开头的行，先看它有几级，把栈里比它深的层级砍掉，再把新标题压进去——这保证栈里永远是从一级标题到当前标题的完整路径，比如“第八章 记忆与检索 > 8.3 RAG系统 > 8.3.4 架构设计”。遇到空行，说明一个段落结束了，把缓冲区里积攒的内容打包成一个段落，并记下它属于哪条标题路径、在原文里的起止位置。`flush_buf` 是一个内部定义的小函数，专门负责“把缓冲区里的内容封成一个段落”，它被三处调用：遇到新标题、遇到空行、以及文件读完之后。

这样切出来的每个段落，都自带一条 `heading_path`。这条路径的价值在检索时会显现：**它让片段在脱离原文后依然知道自己属于哪一节**，回答时可以标注“来源：8.3.4 架构设计”，而不是笼统地说“来自这个文档”。

段落切好之后，再按 token 数量组合成块：

```python
def _chunk_paragraphs(paragraphs: List[Dict], chunk_tokens: int, overlap_tokens: int) -> List[Dict]:
    """基于Token数量的智能分块"""
    chunks: List[Dict] = []
    cur: List[Dict] = []
    cur_tokens = 0
    i = 0

    while i < len(paragraphs):
        p = paragraphs[i]
        p_tokens = _approx_token_len(p["content"]) or 1

        if cur_tokens + p_tokens <= chunk_tokens or not cur:
            cur.append(p)
            cur_tokens += p_tokens
            i += 1
        else:
            # 生成当前分块
            content = "\n\n".join(x["content"] for x in cur)
            start = cur[0]["start"]
            end = cur[-1]["end"]
            heading_path = next((x["heading_path"] for x in reversed(cur) if x.get("heading_path")), None)

            chunks.append({
                "content": content,
                "start": start,
                "end": end,
                "heading_path": heading_path,
            })

            # 构建重叠部分
            if overlap_tokens > 0 and cur:
                kept: List[Dict] = []
                kept_tokens = 0
                for x in reversed(cur):
                    t = _approx_token_len(x["content"]) or 1
                    if kept_tokens + t > overlap_tokens:
                        break
                    kept.append(x)
                    kept_tokens += t
                cur = list(reversed(kept))
                cur_tokens = kept_tokens
            else:
                cur = []
                cur_tokens = 0

    # 处理最后一个分块
    if cur:
        content = "\n\n".join(x["content"] for x in cur)
        start = cur[0]["start"]
        end = cur[-1]["end"]
        heading_path = next((x["heading_path"] for x in reversed(cur) if x.get("heading_path")), None)

        chunks.append({
            "content": content,
            "start": start,
            "end": end,
            "heading_path": heading_path,
        })

    return chunks
```

这个循环在做一件朴素的事：**往当前块里塞段落，塞不下就结算，然后带着一小段尾巴开新块**。三个细节值得看：

- `or not cur` 保证了即使某个段落本身就超过块大小，也至少会独占一个块，不会陷入死循环。
- **重叠（overlap）**是整个分块策略里最反直觉、也最关键的设计。新块不是从空开始，而是保留上一块的末尾几个段落。为什么？因为一段完整的论述可能刚好被切在中间——比如“三种遗忘策略”的说明横跨两块，如果新块里没有上一块的尾部，“策略二”就失去了前文语境，检索到它的模型只看到半截话。重叠让**被切断的内容在下一块里有完整的再现机会**。
- 反向遍历 `reversed(cur)` 是构建重叠的常规做法：从最后一段往前拿，拿到超过重叠额度为止，这样重叠部分总是紧邻前文的尾部内容。

分块要控制大小，就需要知道文本的“token 数量”。这里的中英文混合估算方法值得一提：

```python
def _approx_token_len(text: str) -> int:
    """近似估计Token长度，支持中英文混合"""
    # CJK字符按1 token计算
    cjk = sum(1 for ch in text if _is_cjk(ch))
    # 其他字符按空白分词计算
    non_cjk_tokens = len([t for t in text.split() if t])
    return cjk + non_cjk_tokens

def _is_cjk(ch: str) -> bool:
    """判断是否为CJK字符"""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF or  # CJK统一汉字
        0x3400 <= code <= 0x4DBF or  # CJK扩展A
        0x20000 <= code <= 0x2A6DF or # CJK扩展B
        0x2A700 <= code <= 0x2B73F or # CJK扩展C
        0x2B740 <= code <= 0x2B81F or # CJK扩展D
        0x2B820 <= code <= 0x2CEAF or # CJK扩展E
        0xF900 <= code <= 0xFAFF      # CJK兼容汉字
    )
```

**Token** 是大语言模型处理文本的最小单位——大致相当于一个词或一个汉字，模型计费、上下文长度限制都以它计数。中文没有空格分词，按“一个汉字算一个 token”来估，英文按空格分词来估，两种加起来就是近似总数。这是估算不是精确计算（真正的分词由具体模型的词表决定），但对“每块控制在 1000 token 左右”这个目的来说够用，而且不需要加载分词器，代价低。`_is_cjk` 里的那些数字区间是汉字在字符编码表里的分布范围，涵盖常用汉字区以及若干扩展区，这样判断能覆盖生僻字。

### 7.3 第三步：统一嵌入与批量入库

文本切好后要变成向量才能被检索。这一步的关键设计是**统一嵌入接口 + 三级兜底**：

```python
def index_chunks(
    store = None,
    chunks: List[Dict] = None,
    cache_db: Optional[str] = None,
    batch_size: int = 64,
    rag_namespace: str = "default"
) -> None:
    """
    Index markdown chunks with unified embedding and Qdrant storage.
    Uses百炼 API with fallback to sentence-transformers.
    """
    if not chunks:
        print("[RAG] No chunks to index")
        return

    # 使用统一嵌入模型
    embedder = get_text_embedder()
    dimension = get_dimension(384)

    # 创建默认Qdrant存储
    if store is None:
        store = _create_default_vector_store(dimension)
        print(f"[RAG] Created default Qdrant store with dimension {dimension}")

    # 预处理Markdown文本以获得更好的嵌入质量
    processed_texts = []
    for c in chunks:
        raw_content = c["content"]
        processed_content = _preprocess_markdown_for_embedding(raw_content)
        processed_texts.append(processed_content)

    # 批量编码
    vecs: List[List[float]] = []
    for i in range(0, len(processed_texts), batch_size):
        part = processed_texts[i:i+batch_size]
        ...
```

这段代码的角色是“把一箱文件送进档案库”。它做的事按顺序是：检查有没有内容要处理；拿到统一的嵌入器并确定向量维度；如果调用方没提供存储，就创建一个默认的向量库；对每个片段做一遍面向嵌入的预处理（比如去掉过多的 Markdown 符号，让模型处理的是语义而不是格式）；最后**按批处理**，每批 64 条一起编码，而不是一条一条来。批量是为了效率——嵌入模型一次处理一批文本比逐条处理快得多。

框架里准备了三级嵌入方案，这是工程上很实用的一招：

| 方案 | 特点 | 适用场景 |
|---|---|---|
| 云端 API（百炼平台 DashScope） | 质量最好，需要联网和密钥，按调用计费 | 有网络、有额度的常态使用 |
| 本地模型（sentence-transformers 系列） | 离线可用，数据不出本机，需要本地算力 | 隐私敏感或网络受限环境 |
| TF-IDF（轻量兜底） | 无需模型、几乎零依赖，但只有字面匹配能力 | 演示、无网络无算力的应急场景 |

文档里配置的本地默认模型是 `sentence-transformers/all-MiniLM-L6-v2`，这是一个句子相似度模型，输出 384 维向量——和配置里 `QDRANT_VECTOR_SIZE=384` 是一致的。（要确认向量维度，可以看模型自己的 `config.json` 里 `hidden_size` 的值，这个模型是 384。）

存储时还有一个容易忽略但很重要的机制：**命名空间隔离**。同一套数据库里可以存多个互不干扰的知识库，检索时带上命名空间参数，只会命中属于它的内容。后面那个文档问答助手正是靠这个机制，让每个用户拥有自己独立的知识库。

### 7.4 高级检索一：多查询扩展（MQE）

基础的向量检索有一个天生的弱点：**它只有一次机会**。用户的问题怎么表述，检索就按什么去找；表述和文档用词差得远，就搜不到。

多查询扩展（Multi-Query Expansion，MQE）的思路很直接：**既然一种问法可能漏，那就多换几种问法，分别去搜，再把结果合并**。比如“如何学习 Python”可以扩展成“Python 入门教程”“Python 学习方法”“Python 编程指南”等等。

```python
def _prompt_mqe(query: str, n: int) -> List[str]:
    """使用LLM生成多样化的查询扩展"""
    try:
        from ...core.llm import HelloAgentsLLM
        llm = HelloAgentsLLM()
        prompt = [
            {"role": "system", "content": "你是检索查询扩展助手。生成语义等价或互补的多样化查询。使用中文，简短，避免标点。"},
            {"role": "user", "content": f"原始查询：{query}\n请给出{n}个不同表述的查询，每行一个。"}
        ]
        text = llm.invoke(prompt)
        lines = [ln.strip("- \t") for ln in (text or "").splitlines()]
        outs = [ln for ln in lines if ln]
        return outs[:n] or [query]
    except Exception:
        return [query]
```

这段代码的角色是“换着法儿再问几遍”。它给模型两条指令：系统指令规定了任务和风格（生成语义等价或互补的查询、中文、简短、不要标点），用户指令给出了原始查询和要求数量。模型返回的是多行文本，代码按行切开、去掉首尾的符号和空白、过滤空行，只取前 `n` 条。

最后那个 `or [query]` 是兜底：如果模型什么都没生成，就返回原始查询本身，保证流程不因为扩展失败而断掉。整个函数还包在 `try` 里，任何异常都退回原始查询。**这种“增强功能失败就退化成基础功能”的写法，是检索系统里很值得保留的习惯**——扩展是加分项，不该成为单点故障。

它对什么查询最有效？**模糊查询和专业术语查询**。用户说“那个关于分布式的资料”，扩展能把“分布式”展开成“分布式系统”“分布式训练”“分布式架构”等具体方向，覆盖更多可能性。

### 7.5 高级检索二：假设文档嵌入（HyDE）

第二个策略针对的是一种更隐蔽的错配。

问题通常是疑问句（“什么是注意力机制？”），文档内容通常是陈述句（“注意力机制是一种让模型在处理某个位置时参考其他位置信息的方法”）。**疑问句和陈述句在语义空间里的落点不一样**，直接拿问题去找文档，是在跨着一条语义鸿沟做匹配。

HyDE（Hypothetical Document Embeddings，假设文档嵌入）的做法是：**先让模型写一段假设性的答案，再用这段答案去找真实文档**。用答案找答案，比用问题找答案更接近。

```python
def _prompt_hyde(query: str) -> Optional[str]:
    """生成假设性文档用于改善检索"""
    try:
        from ...core.llm import HelloAgentsLLM
        llm = HelloAgentsLLM()
        prompt = [
            {"role": "system", "content": "根据用户问题，先写一段可能的答案性段落，用于向量检索的查询文档（不要分析过程）。"},
            {"role": "user", "content": f"问题：{query}\n请直接写一段中等长度、客观、包含关键术语的段落。"}
        ]
        return llm.invoke(prompt)
    except Exception:
        return None
```

这里最反直觉的一点是：**假设答案的内容不必正确**。检索要的不是正确答案，而是一段“长得像答案的文本”——它包含该领域的术语、该有的表述风格、该出现的关键概念。有了这些特征，向量就落到了文档所在的区域附近，检索精度自然提升。所以函数里明确要求“直接写一段中等长度、客观、包含关键术语的段落”并特别注明“不要分析过程”——分析过程会把向量拉向“关于这个问题的讨论”，而我们要的是“这个问题的解答”。

对专业领域查询，HyDE 的收益最明显：它自动生成了包含领域术语的文本，而用户的口语化问法里往往没有这些术语。

### 7.6 两个策略怎么合起来用

框架把 MQE 和 HyDE 整合成一个扩展检索框架，通过参数开关控制：

```python
def search_vectors_expanded(
    store = None,
    query: str = "",
    top_k: int = 8,
    rag_namespace: Optional[str] = None,
    only_rag_data: bool = True,
    score_threshold: Optional[float] = None,
    enable_mqe: bool = False,
    mqe_expansions: int = 2,
    enable_hyde: bool = False,
    candidate_pool_multiplier: int = 4,
) -> List[Dict]:
    """Search with query expansion using unified embedding and Qdrant."""
    if not query:
        return []

    ...
    # 查询扩展
    expansions: List[str] = [query]

    if enable_mqe and mqe_expansions > 0:
        expansions.extend(_prompt_mqe(query, mqe_expansions))
    if enable_hyde:
        hyde_text = _prompt_hyde(query)
        if hyde_text:
            expansions.append(hyde_text)

    # 去重和修剪
    uniq: List[str] = []
    for e in expansions:
        if e and e not in uniq:
            uniq.append(e)
    expansions = uniq[: max(1, len(uniq))]

    # 分配候选池
    pool = max(top_k * candidate_pool_multiplier, 20)
    per = max(1, pool // max(1, len(expansions)))

    # 构建RAG数据过滤器
    where = {"memory_type": "rag_chunk"}
    if only_rag_data:
        where["is_rag_data"] = True
        where["data_source"] = "rag_pipeline"
    if rag_namespace:
        where["rag_namespace"] = rag_namespace

    # 收集所有扩展查询的结果
    agg: Dict[str, Dict] = {}
    for q in expansions:
        qv = embed_query(q)
        hits = store.search_similar(
            query_vector=qv,
            limit=per,
            score_threshold=score_threshold,
            where=where
        )
        for h in hits:
            mid = h.get("metadata", {}).get("memory_id", h.get("id"))
            s = float(h.get("score", 0.0))
            if mid not in agg or s > float(agg[mid].get("score", 0.0)):
                agg[mid] = h

    # 按分数排序返回
    merged = list(agg.values())
    merged.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    return merged[:top_k]
```

整个流程是“**扩展 → 检索 → 合并**”三步，每一步都有值得学的设计：

**扩展**：`expansions` 列表先放进原始查询，再按开关追加 MQE 生成的多个查询和 HyDE 生成的假设文档。原始查询永远保留在这批里，这一点很重要——扩展是增补，不是替换。

**去重与候选池分配**：`uniq` 循环把重复的、空的扩展查询剔掉（模型的输出可能重复，也可能恰好和原查询一样）。然后算每个扩展查询分到多少候选名额：先把总候选池定为 `top_k × candidate_pool_multiplier`，默认乘 4，且至少 20 条；再把它平均分给每个扩展查询。**候选池要放大到 4 倍的原因**是最终只要 top_k 条，但不同扩展查询打捞上来的结果会互相重叠，不多取一些，合并后可能凑不够想要的条数。

**过滤条件**（`where` 那段）：只搜属于 RAG 知识库的数据（`is_rag_data` 为真、来源是 `rag_pipeline`），并且限定在指定的命名空间内。这道过滤把记忆系统里其他类型的数据排除在外，避免检索串台。

**合并**：`agg` 是一个以记忆编号为键的字典，作用是去重——同一个片段被多个扩展查询搜到时，只保留分数最高的那次。循环结束后按分数从高到低排序，取前 `top_k` 条。这样就完成了“多个查询的结果合并成一个高质量列表”。

三种用法的选择建议：

- **一般查询**：启用 MQE 就够。用词多样性是主要问题，多换几种说法就能覆盖。
- **专业领域查询**：MQE + HyDE 一起上。术语鸿沟和表述鸿沟同时存在，需要两个策略配合。
- **性能敏感场景**：只用基础检索，或者只启用 MQE。每一次扩展查询都要额外调用模型和向量检索，延迟和成本会成倍增加。

材料在这里表达了一个值得记住的态度：这些方法只是扩展介绍，实际场景里还是要自己试验，找适合当前问题的方案。

## 8. 实战：一个能记住你学习过程的文档问答助手

前面所有零件在这里拼成一个完整应用：一个基于网络的智能文档问答助手。它的场景很日常——处理大量技术文档、研究论文、产品手册，传统阅读方式很难快速定位信息，更谈不上把知识关联起来。

### 8.1 五步闭环

整个助手由五个步骤串成一个闭环：

1. **处理文档**：把 PDF 转成 Markdown、智能分块、向量化入库，同时把“加载了某文档”这件事记进记忆系统。
2. **检索问答**：MQE 和 HyDE 提升召回与精度，检索结果也记进记忆系统。
3. **记忆管理**：完整展示添加、检索、整合、遗忘四类操作。
4. **智能路由**：根据问题类型，决定这次该问知识库还是问记忆。
5. **学习报告**：把统计信息汇总成一份可存档的报告。

闭环的意思是每一步的产物都会回流到系统里：处理出的知识进知识库，发生的事件进记忆，问答的结果又成为下一次可以参考的经历。

### 8.2 初始化：两个隔离维度

```python
class PDFLearningAssistant:
    """智能文档问答助手"""

    def __init__(self, user_id: str = "default_user"):
        self.user_id = user_id
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # 初始化工具
        self.memory_tool = MemoryTool(user_id=user_id)
        self.rag_tool = RAGTool(rag_namespace=f"pdf_{user_id}")

        # 学习统计
        self.stats = {
            "session_start": datetime.now(),
            "documents_loaded": 0,
            "questions_asked": 0,
            "concepts_learned": 0
        }

        # 当前加载的文档
        self.current_document = None
```

这个初始化做了四件事，其中两件是隔离设计：

- **用户级记忆隔离**：`MemoryTool(user_id=user_id)`——不同用户的工作记忆、情景记忆、语义记忆、感知记忆完全独立，互不可见。
- **知识库级隔离**：`RAGTool(rag_namespace=f"pdf_{user_id}")`——每个用户有自己的 PDF 知识库，命名空间用 `pdf_` 前缀加用户编号，既区分了用户，也区分了知识库和记忆库这两类数据。
- **会话管理**：`session_id` 标记单次学习会话，让“这次学习都干了什么”成为一个可查询的单位。
- **统计信息**：`stats` 记录四项指标——会话开始时间、加载文档数、提问次数、学习笔记数，供最后生成报告。

这两种隔离不能合并成一种，因为**它们隔离的是两种不同的东西**：记忆隔离的是“你的经历”，知识库隔离的是“你的资料”。同一个用户可以有多份资料，同一份资料也可能被多个用户加载。

### 8.3 加载文档：一次调用，四件事

```python
def load_document(self, pdf_path: str) -> Dict[str, Any]:
    """加载PDF文档到知识库"""
    if not os.path.exists(pdf_path):
        return {"success": False, "message": f"文件不存在: {pdf_path}"}

    start_time = time.time()

    # 【RAGTool】处理PDF: MarkItDown转换 → 智能分块 → 向量化
    result = self.rag_tool.execute(
        "add_document",
        file_path=pdf_path,
        chunk_size=1000,
        chunk_overlap=200
    )

    process_time = time.time() - start_time

    if result.get("success", False):
        self.current_document = os.path.basename(pdf_path)
        self.stats["documents_loaded"] += 1

        # 【MemoryTool】记录到学习记忆
        self.memory_tool.execute(
            "add",
            content=f"加载了文档《{self.current_document}》",
            memory_type="episodic",
            importance=0.9,
            event_type="document_loaded",
            session_id=self.session_id
        )
        # ... 返回成功信息
```

这段代码里的两个动作恰好展示了 RAG 和记忆的分工：

**第一个动作是 RAG 的活**：`add_document` 一口气触发完整流水线——MarkItDown 转换、PDF 增强处理、智能分块、向量化存储。调用方只需要给文件路径和两个分块参数：`chunk_size=1000` 表示每块大致 1000 token，`chunk_overlap=200` 表示相邻块重叠约 200 token。**整条复杂流水线被压缩成一次调用**，这是把能力封装成工具的直接收益。

**第二个动作是记忆的活**：文档加载成功后，把“加载了某文档”写进情景记忆，重要性给到 0.9（这是用户明确的学习行为，值得长期记住），事件类型标记为 `document_loaded`，并关联当前会话编号。

为什么用情景记忆而不是其他类型？**因为这是一件有确切时间戳的具体事件**，不是抽象知识，也不是临时的会话状态。它将来要回答的是“我什么时候加载过这份文档”“这次学习我处理了几份资料”这类回顾性问题。

### 8.4 提问：两条记忆线，一条检索线

```python
def ask(self, question: str, use_advanced_search: bool = True) -> str:
    """向文档提问"""
    if not self.current_document:
        return "⚠️ 请先加载文档！"

    # 【MemoryTool】记录问题到工作记忆
    self.memory_tool.execute(
        "add",
        content=f"提问: {question}",
        memory_type="working",
        importance=0.6,
        session_id=self.session_id
    )

    # 【RAGTool】使用高级检索获取答案
    answer = self.rag_tool.execute(
        "ask",
        question=question,
        limit=5,
        enable_advanced_search=use_advanced_search,
        enable_mqe=use_advanced_search,
        enable_hyde=use_advanced_search
    )

    # 【MemoryTool】记录到情景记忆
    self.memory_tool.execute(
        "add",
        content=f"关于'{question}'的学习",
        memory_type="episodic",
        importance=0.7,
        event_type="qa_interaction",
        session_id=self.session_id
    )

    self.stats["questions_asked"] += 1
    return answer
```

一次提问在系统里留下了三样东西，用途各不相同：

**工作记忆里的“提问: 某问题”**（重要性 0.6）：这是当下这轮对话的临时状态，作用是让助手知道“刚才聊到哪了”，会话结束就清理。

**RAG 检索出的答案**：这是用户真正要的东西。`enable_mqe` 和 `enable_hyde` 都打开，意味着这次检索会生成多个扩展查询和一段假设文档，合并结果后取前 5 条作为依据。

**情景记忆里的“关于某问题的学习”**（重要性 0.7）：这是留给未来的一条经历记录。将来用户问“我上次问过什么”，或者系统生成学习报告时，这条记录就会被检索出来。

三种记忆用三种重要性（0.6 / 0.7 / 0.9）不是随意的，它反映了一个判断标准：**这条信息对未来的价值有多大**。临时提问的状态价值最低，学习事件价值较高，文档加载这种明确的里程碑最高。

### 8.5 笔记、回顾和报告

```python
def add_note(self, content: str, concept: Optional[str] = None):
    """添加学习笔记"""
    self.memory_tool.execute(
        "add",
        content=content,
        memory_type="semantic",
        importance=0.8,
        concept=concept or "general",
        session_id=self.session_id
    )
    self.stats["concepts_learned"] += 1

def recall(self, query: str, limit: int = 5) -> str:
    """回顾学习历程"""
    result = self.memory_tool.execute(
        "search",
        query=query,
        limit=limit
    )
    return result

def get_stats(self) -> Dict[str, Any]:
    """获取学习统计"""
    duration = (datetime.now() - self.stats["session_start"]).total_seconds()
    return {
        "会话时长": f"{duration:.0f}秒",
        "加载文档": self.stats["documents_loaded"],
        "提问次数": self.stats["questions_asked"],
        "学习笔记": self.stats["concepts_learned"],
        "当前文档": self.current_document or "未加载"
    }
```

这三个方法的记忆类型分配很能说明问题：

- `add_note` 写的是**语义记忆**（重要性 0.8）。学习笔记里通常是“我理解到的概念和规律”，脱离具体时间也成立，正是语义记忆该装的东西。`concept` 字段给出这条笔记属于哪个概念，方便将来按主题聚合。
- `recall` 不指定记忆类型，让它跨所有类型检索——因为“回顾学习历程”本来就可能需要事件、知识、对话一起看。
- `get_stats` 只做算术，不碰记忆系统，但它的数据来源正是前面每一次操作时的计数。

报告生成把这些整合成一份可存档的文件：

```python
def generate_report(self, save_to_file: bool = True) -> Dict[str, Any]:
    """生成学习报告"""
    memory_summary = self.memory_tool.execute("summary", limit=10)
    rag_stats = self.rag_tool.execute("stats")

    duration = (datetime.now() - self.stats["session_start"]).total_seconds()
    report = {
        "session_info": {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "start_time": self.stats["session_start"].isoformat(),
            "duration_seconds": duration
        },
        "learning_metrics": {
            "documents_loaded": self.stats["documents_loaded"],
            "questions_asked": self.stats["questions_asked"],
            "concepts_learned": self.stats["concepts_learned"]
        },
        "memory_summary": memory_summary,
        "rag_status": rag_stats
    }

    if save_to_file:
        report_file = f"learning_report_{self.session_id}.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        report["report_file"] = report_file

    return report
```

报告分四块：会话信息（谁、什么时候、多久）、学习指标（三项计数）、记忆摘要（从记忆系统取的概览）、知识库状态（从 RAG 系统取的统计）。最后以 JSON 格式写盘，文件名带上会话编号，所以每次学习的报告都可以独立存档。

这段代码体现了一个实用的组织方式：**报告不重新计算任何东西，只是把散落在各处的记录汇总起来**。这要求前面每个环节在做事时顺手把数据留下——这个习惯在需要审计和统计的系统里是必须的。

### 8.6 一个必须想清楚的问题：查资料还是查记忆

这个案例里有一个容易被忽略的设计难点：用户问“什么是注意力机制”和问“我上次问过什么”是两类完全不同的问题。**前者应该去查知识库（RAG），后者应该去查记忆系统**。

判断依据来自问题的性质：

- 问的是**文档里的知识**（概念、定义、方法、结论）→ 走 RAG。答案在资料里，需要的是检索到依据。
- 问的是**用户自己的经历**（我加载过什么、问过什么、学到哪了、我的偏好是什么）→ 走记忆系统。答案在交互历史里，需要的是把相关记录找出来。
- 问的是**需要两者结合的问题**（“结合我上次的疑问，再讲讲这个概念”）→ 两条路都要走，先取记忆里的上下文，再取知识库里的内容，一起交给模型。

案例里的 `ask` 方法默认走 RAG，`recall` 方法走记忆。要做得更完善，需要一个“智能路由”机制自动判断问题该走哪条路——这也是材料的习题之一。判断的核心信号是问题的主语：主语指向“文档、书、资料、这个概念”时倾向 RAG，指向“我、之前、上次、我记得”时倾向记忆。

## 9. 常见误解

**误解一：模型能记住对话，所以“记忆”是个伪需求。**

模型是无状态的，这是设计属性而非缺陷。你感受到的“记得”，全部来自应用把历史消息重新拼进提示词。这套机制有三个硬边界：历史一旦超出可处理长度，早期内容就丢失（对应文章开头讲的上下文丢失）；历史只在当前进程或当前会话里存在，重启即消失；历史是原样堆积的，没有重要性排序，也没有主动遗忘——用它堆久了，重要的和随口说的混在一起。

这正是记忆系统要解决的三件事：把重要信息持久化（存储）、按相关性而不是按时间顺序取回（检索）、把噪声清出去（遗忘）。材料里 `SimpleAgent` 那个例子把边界演示得很清楚：同一实例内可以带上最近上下文，但它不会跨会话持久化，也不能长期检索、遗忘和整合。

**误解二：有了 RAG 就不用管模型的知识了，检索能解决一切。**

RAG 解决的是“事实从哪来”，不解决“事实怎么用”。检索回来的片段需要模型理解、筛选、组织成答案；检索本身也可能失败——分块不合理导致关键信息被切断，嵌入模型理解不了专业术语，问题表述与文档用词差距太大。文章里那些高级策略（MQE 扩大召回、HyDE 缩小语义鸿沟、候选池倍数放大再精选）存在的理由，正是因为基础检索会漏。

更实际的判断标准是：**RAG 提升的是“有依据”的能力，不是“更强的推理”**。给一个不擅长推理的模型配一个完美的知识库，它依然可能把材料组织错。两类问题要分开处理。

**误解三：向量数据库就是“让模型变聪明”的组件，有了它等于给模型升级了。**

向量数据库是一个**检索引擎**，它做的是把文本变成向量、按相似度找最近邻。它不给模型增加任何知识，也不改变模型的参数或能力。整个 RAG 流程里，向量库只承担“把最相关的片段找出来”这一个环节，前面还有文档解析、分块、嵌入，后面还有上下文组装和生成。

这一点也解释了为什么 RAG 系统的效果往往卡在**分块**上，而不是卡在数据库上：库再好，喂进去的片段是错的，检索结果就是错的。这也是这篇文章花了大量篇幅讲标题层次分块和重叠策略的原因。

**误解四：长上下文窗口会取代 RAG，把整本书塞进去就行了。**

从材料的角度看，这个说法混淆了两件事：**能不能放进去**和**放进去有没有用**。把整份文档塞进上下文，模型面对的是大量无关内容，注意力会被分散，关键信息被淹没的概率上升；而且每次提问都要重新处理全部内容，成本和延迟随文档规模线性增长；文档更新时也没有增量机制，只能整体重来。

RAG 的价值不在省空间，而在**筛选**：把与当前问题最相关的那几个片段挑出来，让模型把注意力集中在有用的材料上。这个思路和记忆系统里“按相关性和重要性检索，而不是按时间顺序全部读一遍”是同一个逻辑——两套系统都在回答“怎么从大量信息里挑出此刻真正需要的那一点”。

**误解五：遗忘机制是数据丢失，应该关掉。**

遗忘是主动的质量控制。四种记忆的评分公式里，重要性权重被刻意限制在 0.8 到 1.2 的窄区间，就是为了防止“重要但跑题”的内容挤占位置；工作记忆有容量上限，超了就丢优先级最低的；`forget` 提供三种策略清理低分、过时、超量的记忆。这些机制不是为了省空间（虽然确实省了），而是为了**保证检索出来的东西是好的**。

一个不遗忘的系统会在三个地方付出代价：检索质量被噪声拉低，每次检索的成本随数据增长上升，过期的信息（比如用户早已不再使用的技术栈）继续影响判断。人类记忆的遗忘曲线也是这个道理——不是把重要的事忘掉，而是让不那么重要的事自然淡出，把注意力留给当下。

**误解六：四种记忆类型只要选一种最强的就行。**

四种记忆对应四种不同形状的问题，没有“最强”。临时状态需要极快的读写（工作记忆），事件需要时间索引和可追溯（情景记忆），知识需要关系推理（语义记忆），多模态需要专业编码器和独立向量空间（感知记忆）。用工作记忆存知识，重启就丢；用语义词存事件，时间信息就没了。

材料在配置里默认启用三种、关闭感知记忆，也正说明了这个逻辑：**选择取决于你要回答什么问题、愿意付出多少资源**，而不是谁更高级。

## 10. 收束：把这一章带走

把整章压缩成一句话：**记忆系统让智能体留住经历，RAG 让智能体的回答有据可查；前者管“我记得什么”，后者管“我依据什么”。**

两套系统的骨架是相通的：都是**写入时就要为将来的检索做准备**（记忆靠类型、重要性、时间戳、会话编号，RAG 靠分块、标题路径、命名空间），都是**检索时不能只看相似度**（记忆要叠加时间衰减和重要性，RAG 用候选池和扩展查询再精选），都**必须处理取舍**（记忆有遗忘和容量上限，RAG 有分块大小与检索成本的权衡）。

读完这一章，可以用下面这组问题去检验任何一个声称“有记忆”或“用了 RAG”的系统：

**关于记忆**

- 它区分了不同类型的信息吗？临时对话状态和长期知识是分开存的吗？
- 一条信息在写入时带了元数据吗——时间、来源、重要性、属于哪个会话？
- 检索时除了相似度，还考虑时间和重要性吗？权重是怎么分配的？
- 有没有遗忘或整合机制？如果只进不出，检索质量会怎样随时间变化？
- 数据是隔离的吗？不同用户的记忆会不会互相污染？

**关于 RAG**

- 文档是怎么分块的？按固定字数切，还是按结构切？有没有重叠？
- 每个片段单独存储时，还带着自己的来源和上下文路径吗？
- 检索用的嵌入模型是什么？它理解得了这个领域的术语吗？
- 一次检索只有一次机会，还是有扩展查询和假设文档？
- 回答时会标注来源吗？用户能不能核查依据？

**关于两者边界**

- 用户的问题是要查资料，还是要回忆经历？系统能自动判断吗？
- 重要的检索结果会不会写回记忆？避免同一个问题反复检索同样的内容？

材料给出的三条学习建议也值得记下：从零到一亲手设计一个基础记忆模块再逐步迭代；在真实项目里对比不同嵌入模型和检索策略，找特定任务下的最优解；把这两套系统用在一个真实项目里检验。第三条尤其关键——这一章所有设计取舍（容量上限该设多少、时间权重该给几分、候选池倍数取多少）都没有唯一正确答案，它们的正确值取决于你要处理什么数据、服务什么场景。

材料最后提到一个方向也值得一提：这套架构可以扩展到客服、技术支持、个人助理等场景。原因不难理解——**“记住用户，依据资料回答”是所有对话型应用的共同底座**，而不只是学习助手的需求。

## 11. 原文与延伸

- 材料原文：[Hello-Agents 第八章 记忆与检索](https://github.com/datawhalechina/hello-agents/blob/main/docs/chapter8/%E7%AC%AC%E5%85%AB%E7%AB%A0%20%E8%AE%B0%E5%BF%86%E4%B8%8E%E6%A3%80%E7%B4%A2.md)
- 所属教程：[Hello-Agents（Datawhale）](https://github.com/datawhalechina/hello-agents)
- 案例用到的文档：[Happy-LLM](https://github.com/datawhalechina/happy-llm) 公测版 PDF
- 材料引用的认知心理学文献：Atkinson, R. C., & Shiffrin, R. M. (1968). *Human memory: A proposed system and its control processes.* In Psychology of Learning and Motivation (Vol. 2, pp. 89–195). Academic Press.
