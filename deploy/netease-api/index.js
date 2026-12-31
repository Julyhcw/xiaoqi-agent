const fs = require("fs");
const os = require("os");
const path = require("path");

// @neteasecloudmusicapienhanced/api 在加载 util/request.js 时会同步读取 tmpdir/anonymous_token
const tokenPath = path.resolve(os.tmpdir(), "anonymous_token");
if (!fs.existsSync(tokenPath)) {
  fs.writeFileSync(tokenPath, "", "utf-8");
}

const generateConfig = require("@neteasecloudmusicapienhanced/api/generateConfig");
const { serveNcmApi } = require("@neteasecloudmusicapienhanced/api/server");

const port = Number(process.env.PORT || 3000);
const host = process.env.HOST || "0.0.0.0";

(async () => {
  await generateConfig();
  await serveNcmApi({
    checkVersion: false,
    port,
    host,
  });
})().catch((err) => {
  console.error("[netease-api] failed to start:", err);
  process.exit(1);
});
