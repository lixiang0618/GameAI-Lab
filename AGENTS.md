# 项目协作

每次完成一项有实质变化的开发或实验记录后，运行相关验证，提交本次变更并推送到 origin/main。保留远程历史，禁止强推。推送失败时明确报告本地提交与失败原因。模型、密钥、上游源码和大批回放不入库。
学习时每个基线分开讲解，先从原版实现和可复现实例开始。

每个自研 Bot 必须独占一个子目录。按主要决策方式分为 bots/search/<name>_bot/（搜索）、bots/rules/<name>_bot/（规则）、bots/rl/<name>_bot/（强化学习）、bots/deep_learning/<name>_bot/（其他深度学习）。深度强化学习归 rl，搜索结合神经网络时在对应 Bot 的 README 写清组件。官方基线保持上游引用，不复制源码。首个搜索模块为 bots/search/atlas_bot/。
