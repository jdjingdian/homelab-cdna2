# local-Qwen4-35B-A3B-MoE4-Dense8

官方 `Qwen4-35B-A3B-FP8` 的混合精度派生变体（针对单卡 MI210 `gfx90a` 优化）：
- **Routed Experts（含 MTP experts，31,488 矩阵）**：`pack-quantized` 对称 INT4 `group_size=128`（7 点 MSE 最优裁剪 + BF16 scale，`avg_cos = 0.993838`, `min_cos = 0.982433`）；
- **Dense 投影（250 矩阵：GDN `in_proj_qkv/z/out_proj`、QSA `q/k/v/o_proj`、`shared_expert`）**：`int-quantized` 逐通道对称 INT8（`avg_cos = 0.999833`, `min_cos = 0.999370`）；
- **保留原生精度**：`embed_tokens`、`lm_head`、`hyper_connection`、`mlp.gate`、`shared_expert_gate`、`in_proj_a/b`、`conv1d`、`indexer`、`norms`、`visual` 以及 `20.5 GiB` FP8 PLE 表（`ple_embedding_dtype=float8_e4m3fn`）。

> 机器可读记录见 `manifest.toml`；校验文件见 `SHA256SUMS` 与 `conversion-report.json`。

## 概要

| 字段 | 值 |
|---|---|
| 模型库路径 | `/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-MoE4-Dense8` |
| 来源 | 本地生成，派生自 `Qwen-Qwen4-35B-A3B-FP8`（ModelScope, rev `54a98b12d7a5...`） |
| 生成工具 | `convert_qwen4_fp8_to_moe4_dense8.py`（MI210 GPU 流式转换，452.3s） |
| 量化 | compressed-tensors `mixed-precision`（Routed INT4-G128 + Dense INT8-ch） |
| GPU 加载显存 | **20.81 GiB**（较 W8A8 `36.54 GiB` 节省 **15.73 GiB**，解锁 1M 原生 BF16 KV + DFlash2 共存） |
| 文件数 | 56 payload（33 个 safetensors 分片） |
| 总大小 | 39.87 GiB (42,806,134,467 B) |
| 质量验证 | `correctness_suite.py` 10/10 PASS（含 32K/128K/250K NIAH）+ 1M (`1,018,062` tok) 双针 NIAH PASS |
| License | `apache-2.0` |

## 文件

| 文件 | 大小 | SHA256 |
|---|---:|---|
| `.gitattributes` | 2.29 KiB | `2a471dc78c0d9f689e25f648f05f420e3430d2fcd2fefeb1bdd42cfe53494c79` |
| `LICENSE` | 11.08 KiB | `50cbab8a892c5f2993b8c7351a99182507472def3b1374558308605d99b86b32` |
| `README-tokenizer.md` | 7.05 KiB | `556377c2ae5fc9fc68c211b11297a9faed48f6244857027046831aeb8b7bc3da` |
| `README.md` | 15.67 KiB | `51bdb3a53735574cf4b41fdd82d633d04ee29fdf0453765a8e7846f32ee6ffd8` |
| `config.json` | 5.99 KiB | `6d2102d22fd71f0b9d548da5e8b94efbfd9b1ba85dd1f727e0f4bf0ee484d5c2` |
| `configuration.json` | 29 B | `8fa209ef18ac53dea0c47cf8d6f4e92c907565a4971bee413c1772e314a251fa` |
| `conversion-report.json` | 1023 B | `c51122f3c559a3692ccb2675e9d023d53ef75ed2a4f05d9a6c9cd5c1fe542ebe` |
| `encoding_qwen4.py` | 31.18 KiB | `eb8360a87317b04d53d219b6fdad84424c97af352f7787ede0148855c4cb439b` |
| `generation_config.json` | 201 B | `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc` |
| `model-00001-of-00033.safetensors` | 1.79 GiB | `9c516282cfa82fb07642d4217426907ca07dc1812f347c9ba4602584edced4f7` |
| `model-00002-of-00033.safetensors` | 1.79 GiB | `d61eb40919008f2f2f19ee119721a9ec9c2e26c16fda3b50729d64b4400619b8` |
| `model-00003-of-00033.safetensors` | 1.79 GiB | `cedaf359996348a411e5326f074471a782a441399d7b9690ce91ab79f39d7e9a` |
| `model-00004-of-00033.safetensors` | 1.79 GiB | `8f38464e7557bc08e11c56466505857936d0c86a9bc7fc3811f58b70f87f5b49` |
| `model-00005-of-00033.safetensors` | 1.79 GiB | `4304458e22571c0a8d11d3b453c61db2b3bbefc1162d3e11b459c25efbbea0bc` |
| `model-00006-of-00033.safetensors` | 1.79 GiB | `71d429169471cdb651082ec2fe6924fcb26c5d71bc3e1dd739f6bdc0b4183e92` |
| `model-00007-of-00033.safetensors` | 1.79 GiB | `6a063bcb2c4fbefd157f00a8fe58c09b9565371440613e37750137366af3f9c7` |
| `model-00008-of-00033.safetensors` | 1.79 GiB | `45765e82265393aed2f66825be163594b6c49330116a22f4a2696375d2a98d38` |
| `model-00009-of-00033.safetensors` | 1.79 GiB | `cee64e34ea12ef071dbd1ad7467b1a6b763529bfc81fb8b719800367f68bf0fc` |
| `model-00010-of-00033.safetensors` | 1.79 GiB | `c71a114fbebd4593d59fc2489548665e828022df9f61782bd63cb0b4934614c9` |
| `model-00011-of-00033.safetensors` | 1.47 GiB | `6c6ded69f280afa627838f57b78b5e7d8fba5070d28abb4fd34f1ec2dd89d0bc` |
| `model-00012-of-00033.safetensors` | 924.73 MiB | `25cc0542031751d98cffbb4c74f429e98b047d530371714def9e292e8d860d6b` |
| `model-00013-of-00033.safetensors` | 792.62 MiB | `f9f3e09c6b9a7e3af2add0a0cea5d3440e2f71bee5e20b20660d24e1e37a1d59` |
| `model-00014-of-00033.safetensors` | 792.62 MiB | `3de0e3126b33a3bd1a701cf0d85e4861eef9b35c7109360bc575ac9133dcb03e` |
| `model-00015-of-00033.safetensors` | 792.62 MiB | `41120b9e7373ffdd043da27009575c6c813c7d4f77c5fb9becf860b2cb628a34` |
| `model-00016-of-00033.safetensors` | 792.62 MiB | `b0a2d9fce212664176a32a4fbaf615ca16804211b73f664fd89a6ee1264e4060` |
| `model-00017-of-00033.safetensors` | 792.69 MiB | `05e6b5245363c1fd67d71c1a16b459bda5da2487b32fb46b5d8255b2f0cd5cb4` |
| `model-00018-of-00033.safetensors` | 792.63 MiB | `2706da6569087540794e3de4770bb8e3375c9ae06bc7413edbbd47203b2f49a2` |
| `model-00019-of-00033.safetensors` | 800.64 MiB | `f2b0dbf8d3f2c70221f6203271b40512fd83144e08b3a85b1f8738547a50857b` |
| `model-00020-of-00033.safetensors` | 793.70 MiB | `98390b96d2918e6ef3c9a00ee6093c1d99db1b60baadff5a53ff638ec5ceabd3` |
| `model-00021-of-00033.safetensors` | 796.63 MiB | `cfc0293169055b4ed4ec47da678d54ec78dffbd639c3078da2426aa7a6750683` |
| `model-00022-of-00033.safetensors` | 792.63 MiB | `158580ccd4b5f3767c2bf8fb7f2f38393c479a61904a98c48dfe9fddab371df4` |
| `model-00023-of-00033.safetensors` | 792.64 MiB | `c039b884facaac9cebf5ff3ae3480d766073021a2514553d1afd502587bb8355` |
| `model-00024-of-00033.safetensors` | 792.63 MiB | `46ffbc8a29105537b27b22a10ef06f15a8e67ec50ac51357ccb0dd19824ecef3` |
| `model-00025-of-00033.safetensors` | 793.63 MiB | `6389aab0a357fba31f56eca6cd106205873a66a327b0d3e2f00f50f9c25c7bdd` |
| `model-00026-of-00033.safetensors` | 792.63 MiB | `9f5c29ddf68fca27015060b79db1c93faf83e97fb21f6d055e8c8dd7d5a5869f` |
| `model-00027-of-00033.safetensors` | 828.69 MiB | `e57a2925fec33b6046e1085099f574c0b28cf6c268944bedc4b8fe5532431341` |
| `model-00028-of-00033.safetensors` | 793.63 MiB | `3f2dada2aad99c978f3f8ba70b91058e571dedfca8d7f8c72a12c2d92a783617` |
| `model-00029-of-00033.safetensors` | 792.69 MiB | `22ebb0c1ba0fb21e29bc5705b5b35f3d225cf3b8cbe8919126a07a8828972652` |
| `model-00030-of-00033.safetensors` | 792.64 MiB | `2e157afca553c4203049e8efc40b1015cd9633247a0a8f79b2cc07856bc454a4` |
| `model-00031-of-00033.safetensors` | 1.28 GiB | `cd7210fdef848570a53ff721086ea228850f5f5ad97720c465c45512fe66fd01` |
| `model-00032-of-00033.safetensors` | 3.17 GiB | `2755c9bf84cf4660c3fc4906474f4fb513792fcdec75c5a1efa22c533e21600f` |
| `model-00033-of-00033.safetensors` | 1.14 GiB | `26eac451fdce3b05ee14e50910c923731e0a2301dab1c49825a4a9d724f7a94d` |
| `model.safetensors.index.json` | 10.21 MiB | `abe8c16a7cf044a315615ec226cbbb0caf1f6fd9960c95138c926d4423083400` |
| `preprocessor_config.json` | 476 B | `87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b` |
| `processing_qwen4.py` | 30.60 KiB | `8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8` |
| `processor_config.json` | 132 B | `7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af` |
| `qwen4_detector.py` | 7.60 KiB | `c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05` |
| `tiktoken.model` | 4.37 MiB | `8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd` |
| `tokenization_qwen4.py` | 14.08 KiB | `90acaf772ae289794cd66414b96daf338ec5620443393ff81db9bd74d7da799f` |
| `tokenizer-compat/chat_template.jinja` | 11.40 KiB | `fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f` |
| `tokenizer-compat/merges.txt` | 3.43 MiB | `c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd` |
| `tokenizer-compat/tokenizer.json` | 12.69 MiB | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |
| `tokenizer-compat/tokenizer_config.json` | 8.10 KiB | `21cbc1e03ec4c0fe7b5c6d6a575000c6cb30839a0149d5eaf7262a05ad4fbb5c` |
| `tokenizer-compat/vocab.json` | 6.65 MiB | `af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42` |
| `tokenizer_config.json` | 7.16 KiB | `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15` |
| `video_preprocessor_config.json` | 471 B | `c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a` |
