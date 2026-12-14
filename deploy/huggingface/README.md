---
title: DocChat
emoji: 📄
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: RAG chatbot that cites sources and refuses off-topic
---

# DocChat: live demo

Ask questions about a small sample knowledge base (a made-up SaaS help center) and get answers that cite their sources. Questions the documents don't cover are refused. You can also add your own `.md`, `.txt` or `.pdf` file: it stays private to your browser tab and is deleted after 60 minutes.

This demo runs with no paid API key: TF-IDF retrieval and an extractive answerer that quotes the best sentences. The same code can use OpenAI, Claude or a local model by changing one setting.

Source code: https://github.com/Amar7784/rag-document-chatbot
