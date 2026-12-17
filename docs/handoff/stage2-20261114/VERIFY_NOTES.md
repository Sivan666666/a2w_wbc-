# 冻结交付校验补充说明

2026-11-14。此说明修正校验命令的运行上下文，不修改冻结包内容、运行证据或阶段结论。

冻结包绑定的交接提交为 `efd6d3fa27074e272ca896e4fa70101be7fe7601`；其后的补充说明提交只更新交接文档，不改变实际训练源码或冻结内容。

服务器冻结包 `README.md` 示例中的 `git bundle verify source-history.bundle` 需要在Git仓库上下文执行；冻结包本身不是Git工作区。不要在冻结包内初始化`.git`。使用以下命令：

```bash
ssh pro5000 'cd /data/zyf/unifp/deliveries/stage2-20261114 && sha256sum -c MANIFEST.sha256'
ssh pro5000 'git -C /data/zyf/unifp/code bundle verify /data/zyf/unifp/deliveries/stage2-20261114/source-history.bundle'
```

本地轻量包校验：

```bash
cd /Users/yu/Data/unifp/deliveries/stage2-20261114
shasum -a 256 -c LOCAL_MANIFEST.sha256
```

服务器payload清单129项、本地轻量清单16项均已通过；源码bundle从正确仓库上下文核验。`SERVER_MANIFEST.sha256`属于服务器完整包，不应在稀疏本地包上当作全量校验。

服务器manifest SHA256：`79ca425a593c91825c0d924dde187ff5c46cb7fd8c456df9304aaf248132a162`。

本地manifest SHA256：`303ba143ed1dc52c4c99e09e9c53c7d5c5136194d3e6bd492e3edba5f830490b`。

补充说明独立放在两端冻结目录旁的 `stage2-20261114.VERIFY.md`，没有回写冻结包。后续独立审查仍在新的reviews目录输出，不把本次执行校验当独立验收。
