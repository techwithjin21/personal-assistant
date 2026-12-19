# ---- Personal Assistant 后端镜像 ----
# LLM 连接信息全部通过环境变量注入(LLM_PROVIDER/LLM_ENDPOINT/LLM_MODEL/LLM_API_KEY),
# 不把 config.yaml 和密钥打进镜像;本地开发才用配置文件。

FROM python:3.11-slim

WORKDIR /app

# 先拷依赖描述再安装,充分利用构建缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# SQLite 数据目录(挂 volume 持久化)
RUN mkdir -p /app/data
VOLUME /app/data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
