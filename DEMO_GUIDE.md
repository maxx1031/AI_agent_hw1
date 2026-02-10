# SimpleCoder 功能演示指南

## 🎬 录屏工具推荐

### macOS 自带录屏
- **快捷键**: `Cmd + Shift + 5`
- 选择 "录制整个屏幕" 或 "录制选定区域"

### 推荐第三方工具
- **OBS Studio** (免费): https://obsproject.com/
- **Kap** (免费, macOS): https://getkap.co/

---

## 🚀 准备工作

```bash
# 1. 进入项目目录
cd /Users/max/Max1031/Course/t2/Course03_AI\ Agent/hw/hw1/p1/agents-pset-1-code/pset-1-simplecoder-agent

# 2. 确保 API Key 已配置
export OPENAI_API_KEY="your-key-here"
# 或者确认 .env 文件存在

# 3. 确保 PATH 包含 simplecoder
export PATH="$PATH:/Users/max/Library/Python/3.9/bin"

# 4. 创建演示目录
mkdir -p demo_project
cd demo_project
```

---

## 📋 功能测试脚本

### 测试 1: 基础功能 - 列出目录和读取文件

```bash
# 演示 list_directory 工具
simplecoder "list all files in the current directory"

# 演示 read_file 工具
simplecoder "read the contents of ../simplecoder/agent.py and explain what it does"
```

### 测试 2: 搜索功能 (search_files)

```bash
# 演示 search_files 工具
simplecoder "search for all functions that contain 'def run' in the parent directory"

# 更复杂的搜索
simplecoder "find all files that import litellm in the ../simplecoder folder"
```

### 测试 3: 创建文件 (write_file)

```bash
# 创建一个简单的 Python 文件
simplecoder "create a hello.py file that prints 'Hello, World!'"

# 验证文件已创建
cat hello.py
python3 hello.py
```

### 测试 4: 编辑文件 (edit_file)

```bash
# 编辑刚创建的文件
simplecoder "edit hello.py to also print the current date and time"

# 验证编辑
cat hello.py
python3 hello.py
```

### 测试 5: 执行代码 (execute_python)

```bash
# 让 agent 执行 Python 代码
simplecoder "write and run a Python script that calculates the first 10 Fibonacci numbers"
```

### 测试 6: RAG 功能 (--use-rag)

```bash
# 使用 RAG 搜索代码库
cd ..  # 回到 simplecoder 目录
simplecoder --use-rag "what does the ASTCodeChunker class do?"

simplecoder --use-rag "how does the permission system work?"
```

### 测试 7: 规划功能 (--use-planning)

```bash
# 使用规划功能创建复杂任务
simplecoder --use-planning "create a simple calculator program with add, subtract, multiply and divide functions"
```

### 测试 8: 交互模式 (--interactive)

```bash
# 进入交互模式
simplecoder --interactive

# 在交互模式中依次输入:
# > list all python files here
# > read the first file
# > add a comment to explain what it does
# > exit
```

---

## 🎮 完整 Demo: 创建文字冒险游戏

这是作业要求的完整演示项目。

### 第一步: 启动交互模式
```bash
cd demo_project
simplecoder --use-planning --interactive
```

### 第二步: 依次输入以下命令

```
> create a simple text adventure game in Python. The game should have:
  1. A player with health and inventory
  2. At least 3 rooms to explore
  3. Items to collect
  4. A simple combat system with a monster
  5. A win condition (defeat the monster)
```

等待 agent 创建游戏...

```
> run the game to test it
```

```
> add a save/load game feature using JSON
```

```
> add color output using ANSI codes to make it more visually appealing
```

```
> exit
```

### 第三步: 手动测试游戏
```bash
python3 adventure_game.py
```

---

## 📝 录制视频要点

### 视频应展示:

1. **开场** (30秒)
   - 显示项目目录结构
   - 显示 `simplecoder --help`

2. **工具演示** (5分钟)
   - list_directory
   - read_file
   - search_files
   - write_file
   - edit_file
   - execute_python

3. **RAG 演示** (2分钟)
   - 使用 `--use-rag` 查询代码库

4. **Planning 演示** (2分钟)
   - 使用 `--use-planning` 分解复杂任务

5. **完整项目** (5-10分钟)
   - 使用 SimpleCoder 创建文字冒险游戏
   - 展示交互式开发过程
   - 运行最终游戏

6. **结尾** (30秒)
   - 显示最终项目文件
   - 总结功能

### 录制技巧:
- 使用大字体 (终端字体 16pt 以上)
- 说话清晰，解释每一步在做什么
- 如果出错，展示如何修复（这也是真实场景）
- 总时长建议 10-15 分钟

---

## 🔧 常见问题

### Q: 命令找不到 simplecoder
```bash
export PATH="$PATH:/Users/max/Library/Python/3.9/bin"
```

### Q: API 错误
```bash
# 检查 API Key
echo $OPENAI_API_KEY
# 或重新加载 .env
source .env
```

### Q: 权限提示太多
```bash
# 使用 auto-approve (仅用于演示)
# 在交互模式中选择 "Allow all operations for this session"
```
