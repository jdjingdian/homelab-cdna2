# 文档索引

| 文档 | 内容 |
|---|---|
| [reproduce.md](reproduce.md) | 从 Ubuntu 24.04 + MI210 到 256K 服务；依赖、wheelhouse、rocprofiler、模型、overlay、启动、验证、回滚 |
| [architecture.md](architecture.md) | 硬件、软件栈、Qwen4 结构、token 路径、显存预算、运行时选择 |
| [models.md](models.md) | 官方 FP8、W8A8 转换、模型库 manifest、tokenizer 注意点 |
| [performance.md](performance.md) | 256K 基线、短上下文、KV、与 llama.cpp 的对比、测量边界 |
| [operations.md](operations.md) | 启停、健康检查、日志、回滚、变更流程 |
| [troubleshooting.md](troubleshooting.md) | 实际遇到的错误和处理方法 |
| [roadmap.md](roadmap.md) | 1M、MTP、DFlash、AITER、多并发、运行时升级 |
| [credits.md](credits.md) | 参考项目和使用到的具体部分 |
| [decisions/](decisions/) | 运行时、量化、PLE offload、运行版本的 ADR |
| [progress/](progress/) | 按月记录推进过程 |

## 建议阅读顺序

1. 先看 README 的当前状态和 256K 结果；
2. 要复现，看 [reproduce.md](reproduce.md)；
3. 要理解为什么这样配，看 [architecture.md](architecture.md) 和 `decisions/`；
4. 要改性能或上下文，看 [roadmap.md](roadmap.md)；
5. 遇到报错，看 [troubleshooting.md](troubleshooting.md)。
