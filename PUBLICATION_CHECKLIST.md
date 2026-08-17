# GitHub 上传前人工确认

当前作品集按以下公开范围整理：

- [x] 前端原型主 HTML 已复制；
- [x] HTML 使用的完整图片库已复制；
- [x] 自包含算法训练、预测、评分交付包已复制；
- [ ] 页面引用的 4 份 PDF 已确认可以公开；
- [ ] 页面中的企业名称、Logo 和外部实验链接已确认可以公开；
- [ ] 训练/测试 CSV 和基线模型产物已确认可以公开及再分发；
- [ ] README 中“项目能力展示”与本人实际贡献一致；
- [x] 未复制 `UI`、`client_api`、`service_api`、Docker 镜像或压缩包；
- [ ] GitHub 上传后逐页检查图片和 PDF 链接；
- [ ] 如需允许第三方使用，已在确认知识产权后补充许可证。

GitHub 普通仓库对单文件大小有限制，首次推送前建议运行：

```powershell
Get-ChildItem -Recurse -File | Where-Object Length -gt 90MB
```

若存在接近或超过 100 MB 的文件，需要移除或改用 Git LFS。
