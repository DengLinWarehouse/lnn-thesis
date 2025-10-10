# 测试运行指南

## 测试文件列表

### 阶段一：核心组件测试
- `test_branch_config.py` - BranchConfig配置类测试（20个测试用例）
- `test_branch_module.py` - BranchModule分支模块测试（17个测试用例）
- `test_branch_manager.py` - BranchManager分支管理器测试（20个测试用例）

### 阶段二：系统集成测试
- `test_branch_aware_life_sequential.py` - BranchAwareLifeSequential测试（12个测试用例）

---

## 运行方式

### 方式1：使用pytest（推荐）

```bash
# 切换到项目根目录
cd .

# 激活conda环境
conda activate life_nn

# 运行所有测试
pytest tests/ -v

# 运行特定测试文件
pytest tests/test_branch_config.py -v

# 运行特定测试类
pytest tests/test_branch_config.py::TestBranchConfigBasic -v

# 运行特定测试方法
pytest tests/test_branch_config.py::TestBranchConfigBasic::test_default_initialization -v

# 显示详细输出
pytest tests/test_branch_config.py -v -s

# 只运行失败的测试
pytest tests/ --lf
```

### 方式2：直接运行Python文件

```bash
# 切换到项目根目录
cd .

# 激活conda环境
conda activate life_nn

# 运行单个测试文件
python tests/test_branch_config.py

# 或者从tests目录运行
cd tests
python test_branch_config.py
```

### 方式3：运行快速验证脚本

```bash
# 在项目根目录
python verify_tests_import.py

# 或运行快速测试
python test_package_import.py
python test_branch_manager_quick.py
```

---

## 测试覆盖率检查

```bash
# 安装coverage
conda install coverage

# 运行测试并收集覆盖率
coverage run -m pytest tests/

# 查看覆盖率报告
coverage report

# 生成HTML报告
coverage html
# 然后在浏览器打开 htmlcov/index.html
```

---

## 常见问题

### Q1: ModuleNotFoundError: No module named 'life_NN'

**原因**：Python找不到`life_NN`模块。

**解决方案**：
1. 确保在项目根目录运行测试
2. 所有测试文件已经包含了路径设置代码：
```python
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

### Q2: pytest命令找不到

**解决方案**：
```bash
# 在life_nn环境中安装pytest
conda activate life_nn
conda install pytest

# 或使用pip
pip install pytest
```

### Q3: YAML相关错误

**解决方案**：
```bash
# 安装pyyaml
conda install pyyaml
# 或
pip install pyyaml
```

---

## 测试统计

### 阶段一测试（已完成）
| 测试文件 | 测试用例数 | 状态 |
|---------|-----------|------|
| test_branch_config.py | 20 | ✅ 完成 |
| test_branch_module.py | 17 | ✅ 完成 |
| test_branch_manager.py | 20 | ✅ 完成 |
| **小计** | **57** | **✅** |

### 阶段二测试（已完成）
| 测试文件 | 测试用例数 | 状态 |
|---------|-----------|------|
| test_branch_aware_life_sequential.py | 12 | ✅ 完成 |
| **小计** | **12** | **✅** |

### 总计
**测试用例总数**: 69个  
**测试覆盖率**: 预计 >90%

---

## 持续集成

### GitHub Actions配置示例

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.8
    - name: Install dependencies
      run: |
        pip install torch pytest pyyaml
    - name: Run tests
      run: |
        pytest tests/ -v
```

---

## 贡献者指南

### 添加新测试

1. 在`tests/`目录创建新文件，命名为`test_<模块名>.py`
2. 在文件开头添加路径设置：
```python
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

3. 使用pytest风格编写测试：
```python
class TestMyFeature:
    def test_basic_functionality(self):
        # 测试代码
        assert True
```

4. 运行测试验证：
```bash
pytest tests/test_<模块名>.py -v
```

---

**更新日期**: 2025-10-09  
**维护者**: DengLinWarehouse

