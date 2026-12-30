# Arch Bay iOS 外壳（Capacitor 9）

一个很薄的原生外壳：打开后直接加载线上网站 `https://horizonyhj.com`（`capacitor.config.json` 的 `server.url`）。页面、接口、登录都还是网站那一套，所以**网站上线了什么，App 里就是什么**；改网页不用重新打包 App。只有改了这个目录里的东西（图标、名称、权限说明、插件）才需要重新装。

背景、决定和上架前还缺什么：[`Doc/ios/README.md`](../Doc/ios/README.md)。

## 装到自己的设备上测试

需要：Mac（Apple 芯片）、Xcode 26、Node 24 或更新（Capacitor 9 的命令行工具要求）、一个 Apple ID。

```bash
cd ios-app
npm install
npx cap sync ios      # 生成 ios/App/App/public 和 capacitor.config.json（这两个不进 git）
npx cap open ios      # 用 Xcode 打开 ios/App/App.xcodeproj
```

在 Xcode 里：

1. 左边点最上面的 **App** 工程，选 TARGETS 里的 **App**，打开 **Signing & Capabilities**。
2. 勾上 *Automatically manage signing*，**Team** 选自己的 Apple ID（没有就点 *Add an Account…* 登录）。
3. 如果提示 Bundle ID 不可用（免费 Apple ID 有时会这样），把 `com.horizonyhj.archbay` 临时改成别的，例如后面加 `.dev`。只在本机改，不要提交。
4. 顶部选运行目标，然后点 ▶：
   - **iPad / iPhone 真机**：用线连上 Mac，设备上点「信任」，并在 设置 → 隐私与安全性 里打开「开发者模式」。第一次装完要在设备的 设置 → 通用 → VPN 与设备管理 里信任自己的开发者证书。
   - **My Mac (Designed for iPad)**：直接在 Mac mini 上当 iPad App 跑。
   - **模拟器**：选任意 iPhone / iPad 模拟器，不需要签名。

免费 Apple ID 签的 App 7 天后过期，过期后重新点一次 ▶ 即可。付费开发者账号（$99/年）签的是一年，并且才能用 TestFlight 和推送。

## 测什么

外壳本身没在真机上跑过（开发环境是 Linux，只有 CI 在模拟器 SDK 上编译通过），下面这些请逐项看一眼：

- 启动：先是米色底的拱门，再进网站；刘海和底部横条没有压住内容。
- 登录后划掉 App 重开，仍然是登录状态。
- 聊天：点输入框，键盘弹起时对话头还在顶部，输入框贴着键盘。
- 切换深色 / 浅色：顶部状态栏的时间和电量看得清。
- 发商品、换头像：能选照片，也能拍照（第一次会弹权限说明）。
- 导出 PDF / 分享卡片、分享按钮：系统分享面板能弹出来。
- 点站外链接（例如 Google Maps）：跳到 Safari，而不是在 App 里打开。
- 开飞行模式后启动：看到「连不上 Arch Bay」和重试按钮；恢复网络后自动回到网站。
- 设置里没有管理入口，也没有网页推送开关（App 里按设计隐藏）。

## 里面有什么

| 路径 | 说明 |
|---|---|
| `capacitor.config.json` | App ID、名称、加载地址、离线页、启动图停留时间 |
| `www/offline.html` | 网站打不开时显示的页面，中英文，不依赖网络 |
| `www/index.html` | 占位；正常情况下不会显示 |
| `ios/App/App/Info.plist` | 相机 / 相册的权限说明、`ITSAppUsesNonExemptEncryption = NO` |
| `ios/App/App/PrivacyInfo.xcprivacy` | 隐私清单：不做追踪，列出收集的数据类型 |
| `ios/App/App/Assets.xcassets` | 图标（1024，无透明）和启动图，由 `scripts/make-assets.mjs` 画出 |
| `ios/App/CapApp-SPM/` | Capacitor 自己管理的 Swift 包，不要手改 |
| `tests/shell.test.mjs` | 上面这些设置的检查，随网站的 `npm test` 一起跑 |

网页这边和外壳有关的代码只有 `frontend/src/lib/platform.js`：`isNativeApp()` 判断是不是在 App 里，`syncNativeStatusBar()` 让状态栏文字颜色跟着站内的深浅色。网页没有引入任何 Capacitor 依赖，用的是外壳注入的 `window.Capacitor`。

## 没做的

- **原生推送（APNs）**：要付费开发者账号和推送证书，还要后端加一条发送通道。现在 App 里没有推送。
- **TestFlight / 上架打包的 CI**：等开发者账号。`.github/workflows/ios-build.yml` 目前只做无签名的模拟器编译。
- **通用链接**（点 `horizonyhj.com` 的分享链接直接进 App）：上 TestFlight 不需要，之后再做。
- 版本号：`MARKETING_VERSION` 是 1.0，build 号是 1，提交 TestFlight 前再定规则。

## 改了之后

- 改 `capacitor.config.json`、`www/` 或加插件：`npx cap sync ios`，再从 Xcode 运行。
- 这个目录的改动不会触发网站部署（`deploy.yml` 的 `paths-ignore` 里有 `ios-app/**`）。
