# Hugging Face Space (Docker SDK) for the DocChat live demo.
# The Space holds only this file and README.md: the app itself is pulled from the public GitHub repo.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DEMO_MODE=true \
    LLM_PROVIDER=extractive \
    EMBEDDING_PROVIDER=tfidf \
    MAX_UPLOAD_MB=2 \
    CLIENT_IP_HEADER=X-Forwarded-For \
    PROJECT_URL=https://github.com/Amar7784/rag-document-chatbot \
    AUTHOR_NAME="Gooty Amar Nath Reddy" \
    AUTHOR_URL=https://amar7784.github.io

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Download the latest code from the main branch. Docker re-checks this file on every build,
# so a rebuild ("Factory rebuild" on the Space) picks up new commits instead of a cached copy.
ADD https://github.com/Amar7784/rag-document-chatbot/archive/refs/heads/main.tar.gz /tmp/src.tar.gz
RUN tar -xzf /tmp/src.tar.gz --strip-components=1 -C /home/user/app \
    && rm /tmp/src.tar.gz \
    && pip install -r requirements.txt \
    && chown -R user:user /home/user/app

USER user
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
