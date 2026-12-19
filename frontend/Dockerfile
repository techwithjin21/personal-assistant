# ---- Personal Assistant 前端镜像(多阶段构建) ----
# deps    -> 安装依赖(npm ci,依赖 package-lock.json)
# builder -> next build(standalone 产物)
# runner  -> 只带运行时文件,镜像最小
#
# 注意:rewrites 代理目标(BACKEND_URL)在 build 阶段固化进产物,
# 因此作为 build ARG 传入;compose 里默认指向 http://backend:8000。

FROM node:22-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

FROM node:22-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
ENV NEXT_TELEMETRY_DISABLED=1
ARG BACKEND_URL=http://localhost:8000
ENV BACKEND_URL=$BACKEND_URL
RUN npm run build

FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0
COPY --from=builder /app/.next/standalone ./
COPY --from=builder /app/.next/static ./.next/static
EXPOSE 3000
CMD ["node", "server.js"]
