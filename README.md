# Clinical Pathway Time Detective (临床路径时间侦探)

从 HIS 提取患者住院轨迹，构建实际路径图，与标准临床路径对比，用 LLM 生成「为什么偏离」的叙事报告，帮助质控科理解路径变异原因。

## 功能特性

- **轨迹提取**：从 HIS 导出的 CSV/Excel 文件中读取患者住院轨迹数据
- **流程发现**：使用 PM4Py 从轨迹数据中发现实际流程图
- **合规性检查**：将实际路径与标准临床路径进行对比，识别三类偏离（顺序偏离、缺失步骤、额外步骤）
- **LLM 叙事生成**：将偏离节点输给 LLM，生成自然语言的偏离原因报告
- **可视化报告**：生成带图表的 HTML 报告，包含流程图、偏离统计、LLM 叙事
- **统计分析**：按科室、诊断、时间段等维度聚合偏离统计
- **异常检测**：使用统计方法检测异常轨迹

## 技术栈

- Python (PM4Py + LLM SDK + 可视化)
- PM4Py：流程挖掘
- Pandas：数据处理
- Matplotlib/Graphviz：可视化
- Jinja2：模板引擎
- Anthropic/OpenAI：LLM 叙事生成
- Click：命令行界面

## 安装

```bash
# 克隆项目
git clone <repository-url>
cd clinical-pathway-time-detective

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 配置 API Key
cp .env.example .env
# 编辑 .env 填入您的 API Key
```

## 使用

### 演示模式

```bash
python -m src.cli demo
```

### 分析轨迹

```bash
python -m src.cli analyze \
  --trajectory data/sample_trajectories.csv \
  --pathway data/standard_pathways/acute_appendicitis.json \
  --output output/
```

### 生成报告

```bash
python -m src.cli report \
  --trajectory data/sample_trajectories.csv \
  --pathway data/standard_pathways/acute_appendicitis.json \
  --format html
```

### CLI 帮助

```bash
python -m src.cli --help
```

## 项目结构

```
clinical-pathway-time-detective/
├── README.md
├── .gitignore
├── requirements.txt
├── .env.example
├── buymeacoffee.png
├── data/
│   ├── sample_trajectories.csv
│   └── standard_pathways/
│       ├── acute_appendicitis.json
│       ├── cholecystectomy.json
│       └── cap.json
└── src/
    ├── __init__.py
    ├── models.py
    ├── loaders.py
    ├── process_mining.py
    ├── conformance.py
    ├── narrator.py
    ├── reporter.py
    ├── visualizer.py
    ├── analytics.py
    ├── anomaly.py
    ├── config.py
    ├── cli.py
    └── templates/
```

## 示例数据

项目自带 3 个常见病种的标准临床路径：

- 急性阑尾炎 (Acute Appendicitis)
- 胆囊切除术 (Cholecystectomy)
- 社区获得性肺炎 (CAP)

示例轨迹数据包含 30 条模拟患者轨迹，含多种偏离场景。

## 输出报告

HTML 报告包含：

- 流程图（Graphviz SVG 格式）
- 偏离统计图表（柱状图、饼图）
- LLM 生成的偏离叙事
- 可按科室、诊断、日期筛选
- 响应式设计，移动端可查看

## 示例输出截图

运行 `python -m src.cli demo` 后，HTML 报告预览：

![HTML 报告截图](docs/report_screenshot.png)

**报告包含以下核心模块：**

- **顶部导航**：可按科室、诊断、日期范围筛选数据
- **流程图面板**：Graphviz SVG 可视化，左侧为图例说明
- **合规性得分**：环形进度图展示整体合规率
- **偏离统计**：柱状图展示各类型偏离占比
- **LLM 叙事区**：自然语言解释偏离原因
- **患者明细表**：可展开查看每条轨迹的偏离详情

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
