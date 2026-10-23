# JSON 数值类型修复：学习率保持 2e-5

## 已定位的根因

149381 的子进程在 AdamW 初始化时报错：

```text
TypeError: '<=' not supported between instances of 'float' and 'str'
```

真实触发链路在本地已复现：

1. YAML 中的 `learning_rate: 2.0e-5` 初始读取为 float。
2. 父进程写入 requested_config.json 时，JSON 使用合法数字 `2e-05`。
3. 旧版 ExperimentConfig.from_yaml 把这个 JSON 当作 YAML 读取，结果是字符串。
4. Dataclass 类型标注不做运行时检查；旧 validate 没有检查优化器数值类型。
5. 模型加载后，AdamW 收到字符串学习率而失败，尚未进行 optimizer 更新。

因此既不是数据集读取问题，也不是这次日志中的 CUDA OOM。`torch_dtype`
deprecated 只是警告，不能解释该 TypeError。

## 修改与未修改内容

- 新的共享配置读取器优先用 json.loads 读取合法 JSON，再支持普通 YAML。
  .json 文件不合法时直接报错，不静默退回 YAML。训练与两个 SRG/CDSG 配置入口
  统一使用该读取器。
- 训练 validate 在加载模型前检查 learning_rate、weight_decay 和 Adam beta
  的数值类型、有限性及合法范围；字符串、布尔值、NaN/Inf 均不能传给优化器。
- config-check 用真正的 CPU AdamW 检查全部 14 arms 的 smoke/full 两套配置，
  共 28 种：实际写 JSON、用子进程相同的读取入口恢复、初始化优化器并更新一步。
  不加载模型、不读取模型权重、不申请 GPU。smoke 提交前自动运行该检查。
- preflight 还会在 GPU 模型工作前重复纯配置往返检查。
- 学习率数值仍为 0.00002；Qwen3-4B、batch4、epoch2、4096 token 和 CDSG
  算法完全不变。不靠修改学习率、降低 token 上限或 batch 来绕过错误。
- 保留 Arrow 只读数据入口，继续校验数据 SHA。新增保存的 SD_PYTHON.path
  自动恢复，避免重连后误用缺 sklearn 的旧解释器。

## 新 release 与实验根目录

代码指纹已经变化，必须解压到新 release，用新的 FULL_ROOT；不要覆盖旧代码、
重写旧 manifest 的源码 SHA 或在旧 run 上混用新代码。

原 run 的全量上下文检查结果、成功的 smoke_gate、失败日志和已有文件均保持
原样。本版没有自动复用旧 gate；新 GPU smoke 会重新校准和验证。无需重新
上传权重或数据。只有两个运行设置文件可以从原 release 复制到新 release：

```text
SD_PYTHON.path
GSM8K_ARROW_DIR.path
```

不要复制旧 FULL_ROOT.path、data_environment_manifest.json、smoke_success.json、
checkpoint、结果或其他完成标记到新 release。

## 远程 Bash：新 release 内执行

复制上述设置文件后，可以单独做 CPU 检查：

```bash
export SD_PYTHON="$(cat SD_PYTHON.path)"
PYTHONPATH="$PWD/src" "$SD_PYTHON" -u scripts/run_qwen3_full.py config-check \
  --spec configs/qwen3_4b_full_documents_v2.yaml
```

期望：

```json
{"config_check": "PASS", "variants": 28, "adamw_cpu_step_checked": true}
```

随后提交 smoke（启动器也会自动做一次 CPU 检查，失败则不会提交）：

```bash
unset FULL_ROOT SD_V2_ROOT
SD_SKIP_DOWNLOAD=1 bash -l scripts/wolffe_start_documents_v2.sh smoke
```

只在新 run 的 smoke_success.json 包含 SMOKE_PASS 且对应 Slurm job 成功完成后，
才提交完整实验：

```bash
bash -l scripts/wolffe_start_documents_v2.sh full
```

尚未验证本修复的远程 GPU 训练成功。先前 H200 的可用显存只有约 13 GB，这是
另一个潜在风险，但不能用它替代这次已确认的配置错误。不要终止其他任务，
也不要未经确认改变实验参数。

## 本地验证

82 项选定回归测试通过，包含真实 Arrow CPU 集成、配置兼容性、错误类型/范围
拒绝、全部 28 种配置的真实 CPU AdamW 初始化和更新。独立 config-check 命令
在本地 Python 3.11 环境通过；另一次 Python 3.12 独立命令出现了 Windows 原生
运行时崩溃，不能记为通过。Python 3.11 的完整测试收集还遇到了既有的 PyArrow/
NumPy 版本不兼容（PyArrow 要求 NumPy>=2.0，环境为 1.26.4），未修改该环境。
后续完整套件复测也遇到 Windows 原生退出；82 项通过指此前那次完整执行，
不是声称所有重复执行均成功。GPU 模型训练仍以远程 smoke 为准。
