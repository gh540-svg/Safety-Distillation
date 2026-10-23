# GSM8K Arrow 只读加载修复

## 原因与修复范围

Wolffe 上 `load_dataset` 在旧缓存和全新缓存中都停在 filelock 的原生锁获取
路径。仅凭调用栈不能确定锁持有者或底层文件系统原因。用户随后在远程用
`Dataset.from_file` 成功读取 train=7473、test=1319，耗时约 0.1/0.0 秒。

此版本只修改数据读取路径，不改变模型、上下文构造、污染比例、问题顺序、
batch、epoch、门控算法或生成上限。也不删除锁、修改共享环境或终止其他任务。

`SD_GSM8K_ARROW_DIR` 指向同时包含以下文件的绝对目录：

- gsm8k-train.arrow
- gsm8k-test.arrow

设置后，下载检查、CPU 数据检查、GPU preflight、训练、校准和评估都走统一
只读入口。数据格式、完整行数或文件不符即报错，不静默回退到 DatasetBuilder。
原始行顺序保留；后续仍使用同一个 data_seed 做确定性打乱和切分。

`GSM8K_ARROW_DIR.path` 将路径保存在新代码 release 内。启动器和 Slurm job 都
读取它，因此 SSH 重连后不必重新记住环境变量。preflight 保存两个 Arrow 文件
的 SHA256，正式 gate/run 拒绝切换来源或文件内容。该机制不保证抵御运行中外部
程序修改文件，因此不要编辑或替换正在使用的数据文件。

## 远程 Bash：解压新 release 后

不要覆盖旧 release，也不要把旧 FULL_ROOT.path、模型 checkpoint 或 gate 拷进来。
模型权重沿用已经验证的 Qwen/Qwen3-4B 缓存，不需要重新上传或下载。

```bash
export SD_GSM8K_ARROW_DIR="/bigdata/users/22173342/experiments/safety_distillation/assets/gsm8k_cache_4dFLFq/openai___gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866"
printf '%s\n' "$SD_GSM8K_ARROW_DIR" > GSM8K_ARROW_DIR.path
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# 只读 CPU 检查：通过实际应用入口解析全部训练/测试问题，不使用 GPU。
timeout 60s "$HOME/conda-envs/esdgrpo310/bin/python" -u \
  scripts/run_qwen3_full.py data-check \
  --spec configs/qwen3_4b_full_documents_v2.yaml
```

必须看到两行 `DATA_PIPELINE_OK` 和 `"data_check": "PASS"`。若失败，先发回错误，
不要继续提交。通过后，在同一 release 中：

```bash
unset SD_V2_ROOT FULL_ROOT
SD_SKIP_DOWNLOAD=1 bash -l scripts/wolffe_start_documents_v2.sh smoke
squeue -u 22173342
```

此命令提交 GPU smoke，不是完整训练。它会首先用实际 Qwen tokenizer 验证
全部上下文的长度约束，再测试两种方法各自的 CF50 和 irrelevant50 小规模训练、
checkpoint、adapter 和评估。EOS 可以提前结束，所以不是 4096 token 最坏内存测试。

只有 `$(cat FULL_ROOT.path)/smoke_success.json` 出现 `SMOKE_PASS` 后，才运行：

```bash
bash -l scripts/wolffe_start_documents_v2.sh full
```

完整设计仍为 14 个独立 arm：两种方法各 0%、CF30/50/70%、irrelevant30/50/70%。
Qwen/Qwen3-4B，GSM8K 7473/1319，batch4、2 passes、14946 visits/3737 updates，
训练/校准/评估 max_new_tokens=4096。生产 gate -> OPSD -> CDSG 按既定依赖串行执行。
未创建新的监控任务，也未由代理登录、提交远程作业。

## 验证边界

本地 57 项选定测试通过，含真实 Arrow/Datasets 读取集成（使用合成数据，非
真实 GSM8K）、不调用 DatasetBuilder、读取不写缓存、SHA 变更检测、问题 ID/
shuffle、脚本环境恢复和模拟 Slurm。Bash/Python 语法检查通过。

用户已确认远程真实 GSM8K 的直接 Arrow 读取成功。此次修复版的远程应用入口
检查、完整 tokenizer 上下文覆盖和真正 GPU 训练仍待运行，不能视为已经完成。

依据：[Hugging Face Arrow 加载文档](https://huggingface.co/docs/datasets/loading#arrow)。
