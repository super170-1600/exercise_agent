# ReverseIE · 结构化记录逆向生成抽取任务

独立 Python 包，以下命令均从 `members/lomo` 运行。版本号沿用源码的 0.1.0。仓库中其他成员的模块不参与运行。

## 安装和离线验证

需要 Python 3.10 或更高版本。建议使用独立虚拟环境。Windows PowerShell 示例

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m reverseie.cli --help
python -B -m pytest tests -q -p no:cacheprovider -rs
python -m reverseie.cli --config configs/pipeline/production.yaml
```

Linux 使用 `source .venv/bin/activate` 激活。基础依赖和版本下限见 [pyproject.toml](pyproject.toml)。按需安装 `python -m pip install -e ".[corpus,parser]"` 以使用 FastEmbed、NumPy 与 spaCy。启用相关功能时另备匹配的模型及参考语料。基础离线流程不需要模型权重。

默认 [production.yaml](configs/pipeline/production.yaml) 使用 synthetic 数据源和 mock 模式，读取 configs/models 下的 domains、generation、task、quality 四份 YAML。在新的输出目录运行，查看 `outputs/current/final/train_pairs.jsonl`。复跑前复制该 YAML 到同一目录并改用未占用的 output_root，避免覆盖已有结果。mock 用于验证流程和格式，不能据此判断线上生成质量。

## 使用自有数据

1. 从 [表格 mock 配置](configs/pipeline/production.tables-smoke.mock.yaml) 复制一份到同级目录。将 includes.source 指向独立的源配置，参考 [数据源模板](configs/sources/all_tables.smoke.template.yaml)，只保留已准备的 datasets。
2. 在本地放置获准使用的表，配置相对包根目录的 path、编码、domain、field_map 和采样上限。核对原列名与字段映射。includes 中的路径相对其所在配置文件解析。表格模板、Schema 注册表与可选的 FEP 路径所指的外部数据不随包提供。
3. 使用相同 CLI 的 --config 参数指向自己的配置。先运行 mock。启用真实服务前检查数据传输授权、输出路径及调用预算。

## 真实服务

[最小 live 示例](configs/pipeline/live-smoke.yaml) 使用单条 synthetic 输入。手动把 DEEPSEEK_API_KEY 注入当前进程环境，或放在个人包根目录未跟踪的 .env 中。使用 `python -m reverseie.cli --config configs/pipeline/live-smoke.yaml` 将产生外部请求并可能计费。一次输入可能触发多次请求。正式表格 live 配置另需对应源数据。不要提交密钥、请求记录或产物。

## 代码路径

- `src/reverseie/cli.py → pipeline.py` 加载配置，预检服务和输入，读取并选择记录，按需检索参考材料，生成正文，验证事实证据、自然度和重复，构造指令与 Gold，经质量门禁后导出。默认单条目标记录。允许省略字段，只有绑定成功且有文本证据的值可进入答案。
- `augmentation/fusion` 提供融合与竞争任务，`application/post_fusion_workflow.py` 的 PostFusionWorkflow.run 组织后续正负监督。配套示例见 tests/unit/test_post_fusion_workflow.py。这些步骤需单独调用，默认 CLI 只导出 Base。
- `augmentation/expression_pool` 和 `configs/augmentation` 提供字段表达与规范化。两个独立验证入口在 experiments/scripts/complexity，参数用 --help 查看。涉及真实列校验时需准备注册表所列 CSV。
- `complexity`、`trace` 和 `tools/measure_ie_complexity.py` 负责复杂度测量及追踪。运行 `python tools/measure_ie_complexity.py --help` 查看 freeze-schema 和 measure。evaluation 仅保留包内校准组件。
- `tools` 还包含数据获取、表达词袋构建、选择器审计。数据下载工具需要网络；运行前核对外部数据的许可及目标路径。

## 复现范围

保留生产源码和验证所需的两个独立 smoke 工具。没有打包付费调用记录、训练框架、评测集、历史实验、外部语料或模型。此版本复现程序和离线流程，不能保证第三方服务的输出逐字相同。

测试通过 tests/public_inputs.py 对缺少外部文件的用例按路径标记 skip。用 -rs 查看明细。FewRel、MAVEN、Online Retail、历史导出样本、历史复测表和 Schema 原始 CSV 需在本地获准补齐后才能验证。未过滤其他失败。发布测试替身已按当前证据列表、顺序审计和参考文本参数接口同步。
