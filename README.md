# Sophia · AI 托福学习助手

Sophia 面向希望用自己的课堂笔记和习作备考托福的学习者。你可以贴出一道阅读题、听力原文、口语回答或作文草稿，请 Sophia 用中文解释难点，用英文示范表达，再围绕同一个问题继续追问。回答下方可展开本轮检索到的原文，方便回到笔记核对建议。

## 试一次口语练习

> I prefer studying alone because it is good. 请参考口语笔记，先问我一个问题，帮我把理由说得更具体。

假设 Sophia 追问「上一次独自学习时，你完成了什么？」你可以接着回答「昨天我关掉手机，半小时读完了一章」，再请它帮你把这段经历写进回答。

> I prefer studying alone. Yesterday, I turned off my phone and finished a chapter in half an hour. Without interruptions, I could follow the author's argument.

这是一个练习示例。仓库附带的 [口语笔记](notes/speaking.txt) 介绍了如何用具体场景支持观点。检索命中时，展开 `[speaking.txt / 片段 1]` 即可对照原文。

## 本地运行

以下命令适用于 Bash，测试环境为 Python 3.14。对话需要可用的 xAI API 密钥，调用可能产生费用。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
read -rsp 'xAI API key: ' XAI_API_KEY
export XAI_API_KEY
python sophia_rag_server.py
```

打开 [本地学习页](http://127.0.0.1:8002/)。也可用 `XAI_API_KEY_FILE` 指向仓库外的密钥文件。默认模型为 `grok-4.3`，可通过 `SOPHIA_XAI_MODEL` 指定账号可用的模型。`SOPHIA_PORT` 控制端口，`XAI_BASE_URL` 控制 API 地址。

## 换成自己的学习资料

把 DOCX、UTF-8 TXT 或 JSON 放在 `notes/` 顶层。首次启动时空库会自动建立索引。增删或修改资料后，在另一个终端运行以下命令重建索引并查看文件名与片段数。

```bash
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8002/rebuild-sophia
curl http://127.0.0.1:8002/health
```

## 实现与边界

- Flask 提供学习页与对话接口。浏览器提交最近 20 条消息，刷新页面会清空页面中的对话。
- Python 提取文档正文并分段，用 384 维特征哈希向量和 Chroma 余弦距离检索。提问时沿用笔记里的关键词有助于匹配。跨语言改写可能漏检。
- Grok 可调用 `search_sophia_knowledge` 获取片段。页面展示检索结果，模型按提示标注引用。检索结果可能与问题无关，请核对原文。
- 索引保存在本机。对话、系统提示及工具返回的文件名和原文片段会发送至配置的模型服务。仅使用允许分享的材料。添加个人笔记时请新建文件，已纳入版本控制的示例文件会继续跟踪修改。
- 本版供个人本机使用，无登录验证。口语和听力通过文字练习，暂不处理音频。Sophia 是独立学习工具，反馈仅供练习参考。
