FROM node:20-alpine

WORKDIR /app

RUN npm config set registry https://registry.npmmirror.com && \
    npm init -y && \
    npm install --omit=dev @neteasecloudmusicapienhanced/api && \
    npm cache clean --force

COPY index.js /app/index.js

ENV PORT=3000
ENV HOST=0.0.0.0
EXPOSE 3000

CMD ["node", "/app/index.js"]
