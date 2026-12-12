# TWT Launcher Studio · Rewrite v3.1.9

行波管高频结构计算程序工作台。基线为 **v3.0.0**，当前版本修复弹窗、关键数据与交互问题。

## 单文件发布

```text
release\TWT_Launcher_Studio.exe
```

- Nuitka 2.8.4，onefile 单文件
- 无控制台窗口
- 版本 3.1.7.0
- Qt 资源与 `app/assets` 已内置
- 首次运行在 exe 同目录生成/读取 `data\launcher.json`
- `release\data\launcher.json` 已随发布复制

## 应用图标

- `app/assets/app.ico`：多尺寸 ICO（16/24/32/48/64/128/256）
- `app/assets/app.png`：1024px 透明 PNG
- `release/TWT_Launcher_Studio.ico`：随发布单独导出的 ICO
- exe 已嵌入同一图标

重新构建：

```powershell
powershell -File build_nuitka.ps1
```

## v3.1.7 关键修复

- 收藏页星标信号已连接：在收藏页取消收藏后，条目与工作台收藏立即消失
- 工作台收藏/最近使用不再截断 10/8 条，显示与对应标签页一致的全部可解析条目
- 历史记录、程序参数 key 路径归一化，修复旧数据查不到的问题
- 左栏展开判断改为完整祖先链，新分组自动展开
- `minimize_on_launch` 默认值统一为 True
- `show_notifications` 开关真正生效
- 启动成功后状态栏危险色复位
- 批量启动遇到缺失程序静默跳过，不再阻塞
- 设置中清空目录保留原路径
- 快速启动不再截断 300 条
- 工作流步骤 hint/note 变化会重置进度
- 环境变量缺少 `=` 时提示
- 字号缩放原地更新，不重建 UI，保留滚动位置与目录展开状态
- 左栏文件夹图标、标题省略、折叠隐藏子行
- 「打开当前目录」从程序真实路径取目录

## 弹窗修复

- 程序行、分组行、总览工作流行全部复用，刷新不删除重建
- Tooltip 全局关闭，程序行不创建 Tooltip
- 顶层窗口判断使用 `windowType()`，修复 `windowFlags() & Qt.Dialog` 误放行所有窗口的问题
- 分组行先 `insertWidget` 再 `show`
- 刷新/切换/主题后清理残留顶层窗口

## 工作台

保留四个面板：

- 工作流
- 收藏程序
- 最近使用
- 分类入口

不再显示顶部统计卡。

## 运行/测试

```powershell
python run.py
python tools/smoke_test.py
python tools/preview.py
```

`tools/smoke_test.py` 当前 **61 项检查**，覆盖扫描、路径归一化、分组/程序行复用、字号原地缩放、刷新身份、收藏取消、搜索、工作流和对话框。
