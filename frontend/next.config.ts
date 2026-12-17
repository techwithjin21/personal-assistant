import type { NextConfig } from "next";

const BACKEND_URL = process.env.BACKEND_URL || "http://localhost:8000";

const nextConfig: NextConfig = {
  // Docker 部署用 standalone 产物(只打包运行时所需文件,镜像更小)
  output: "standalone",
  // 明确工作区根目录,避免上级目录存在其他 lockfile 时推断错误
  outputFileTracingRoot: __dirname,
  // 当前环境的 Node fs 代理层与 webpack 持久缓存不兼容,构建期关闭缓存
  webpack: (config) => {
    config.cache = false;
    return config;
  },
  // 前端通过 /backend/* 代理访问 FastAPI,避免浏览器跨域问题
  async rewrites() {
    return [
      {
        source: "/backend/:path*",
        destination: `${BACKEND_URL}/:path*`,
      },
    ];
  },
};

export default nextConfig;
