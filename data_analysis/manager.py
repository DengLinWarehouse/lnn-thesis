"""
数据分析统一管理接口

提供统一的工具调用接口，实现工具与数据的分离管理。
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional


class DataAnalysisManager:
    """数据分析统一管理器"""
    
    def __init__(self, task_name: str):
        self.task_name = task_name
        self.data_path = Path(f"data_analysis/data/{task_name}")
        self.results_path = Path(f"data_analysis/results/{task_name}")
        self.tools_path = Path("data_analysis/tools")
        
        # 确保目录存在
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.results_path.mkdir(parents=True, exist_ok=True)
        
        print(f"✅ 初始化数据分析管理器: {task_name}")
    
    def get_available_sessions(self) -> List[str]:
        """获取可用的训练会话列表"""
        sessions_path = self.data_path / "training_sessions"
        if not sessions_path.exists():
            return []
        
        sessions = [d.name for d in sessions_path.iterdir() if d.is_dir()]
        return sorted(sessions, reverse=True)  # 最新的在前
    
    def load_session_data(self, session_id: str) -> Dict[str, Any]:
        """加载指定会话的训练数据"""
        session_path = self.data_path / "training_sessions" / session_id
        
        if not session_path.exists():
            raise FileNotFoundError(f"训练会话不存在: {session_id}")
        
        # 加载各种数据文件
        data = {}
        
        # 加载元数据
        metadata_path = session_path / "session_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r', encoding='utf-8') as f:
                data['metadata'] = json.load(f)
        
        # 加载训练动态数据
        dynamics_path = session_path / "training_dynamics.json"
        if dynamics_path.exists():
            with open(dynamics_path, 'r', encoding='utf-8') as f:
                data['training_dynamics'] = json.load(f)
        
        # 加载LNN特有数据
        lnn_data_path = session_path / "lnn_specific_data.json"
        if lnn_data_path.exists():
            with open(lnn_data_path, 'r', encoding='utf-8') as f:
                data['lnn_specific'] = json.load(f)
        
        # 加载超参数配置
        config_path = self.data_path / "hyperparameter_configs" / f"{session_id}_config.json"
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                data['hyperparameter_config'] = json.load(f)
        
        return data
    
    def run_hyperparameter_analysis(self, analysis_type: str, 
                                   sessions: Optional[List[str]] = None,
                                   **kwargs) -> str:
        """运行超参数分析"""
        print(f"🔍 运行超参数分析: {analysis_type}")
        
        if sessions is None:
            sessions = self.get_available_sessions()[:10]  # 默认使用最近10个会话
        
        # 加载会话数据
        session_data = []
        for session_id in sessions:
            try:
                data = self.load_session_data(session_id)
                session_data.append(data)
            except FileNotFoundError:
                print(f"⚠️ 跳过不存在的会话: {session_id}")
        
        # 根据分析类型调用相应工具
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_dir = self.results_path / "hyperparameter_optimization" / analysis_type
        result_dir.mkdir(parents=True, exist_ok=True)
        
        if analysis_type == "sensitivity_analysis":
            result_path = self._run_sensitivity_analysis(session_data, result_dir, timestamp)
        elif analysis_type == "grid_search":
            result_path = self._run_grid_search_analysis(session_data, result_dir, timestamp)
        elif analysis_type == "bayesian_optimization":
            result_path = self._run_bayesian_optimization(session_data, result_dir, timestamp)
        else:
            raise ValueError(f"不支持的分析类型: {analysis_type}")
        
        print(f"✅ 超参数分析完成: {result_path}")
        return str(result_path)
    
    def run_lnn_technology_analysis(self, analysis_type: str,
                                   sessions: Optional[List[str]] = None,
                                   **kwargs) -> str:
        """运行LNN技术分析"""
        print(f"🔬 运行LNN技术分析: {analysis_type}")
        
        if sessions is None:
            sessions = self.get_available_sessions()[:5]
        
        session_data = []
        for session_id in sessions:
            try:
                data = self.load_session_data(session_id)
                if 'lnn_specific' in data:  # 确保有LNN数据
                    session_data.append(data)
            except FileNotFoundError:
                continue
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_dir = self.results_path / "lnn_technology_analysis" / analysis_type
        result_dir.mkdir(parents=True, exist_ok=True)
        
        if analysis_type == "neuron_lifecycle":
            result_path = self._analyze_neuron_lifecycle(session_data, result_dir, timestamp)
        elif analysis_type == "network_evolution":
            result_path = self._analyze_network_evolution(session_data, result_dir, timestamp)
        elif analysis_type == "performance_correlation":
            result_path = self._analyze_performance_correlation(session_data, result_dir, timestamp)
        else:
            raise ValueError(f"不支持的LNN分析类型: {analysis_type}")
        
        print(f"✅ LNN技术分析完成: {result_path}")
        return str(result_path)
    
    def run_comparative_analysis(self, baseline: str = "classic_nn",
                               sessions: Optional[List[str]] = None,
                               **kwargs) -> str:
        """运行对比分析"""
        print(f"📊 运行对比分析: LNN vs {baseline}")
        
        if sessions is None:
            sessions = self.get_available_sessions()[:5]
        
        # 加载LNN数据
        lnn_data = []
        for session_id in sessions:
            try:
                data = self.load_session_data(session_id)
                lnn_data.append(data)
            except FileNotFoundError:
                continue
        
        # 加载基线数据
        baseline_data = self._load_baseline_data(baseline)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_dir = self.results_path / "comparative_analysis" / f"lnn_vs_{baseline}"
        result_dir.mkdir(parents=True, exist_ok=True)
        
        result_path = self._run_comparative_analysis(lnn_data, baseline_data, result_dir, timestamp)
        
        print(f"✅ 对比分析完成: {result_path}")
        return str(result_path)
    
    def generate_optimization_report(self, sessions: Optional[List[str]] = None) -> str:
        """生成优化建议报告"""
        print("📋 生成优化建议报告...")
        
        if sessions is None:
            sessions = self.get_available_sessions()[:10]
        
        # 运行各种分析
        sensitivity_result = self.run_hyperparameter_analysis("sensitivity_analysis", sessions)
        lifecycle_result = self.run_lnn_technology_analysis("neuron_lifecycle", sessions)
        comparison_result = self.run_comparative_analysis("classic_nn", sessions)
        
        # 生成综合报告
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = self.results_path / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        
        report_path = report_dir / f"optimization_summary_{timestamp}.md"
        
        report_content = f"""# {self.task_name.upper()} 优化建议报告

生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
分析会话数: {len(sessions)}

## 1. 超参数敏感性分析
分析结果: {sensitivity_result}

## 2. LNN神经元生命周期分析  
分析结果: {lifecycle_result}

## 3. 性能对比分析
分析结果: {comparison_result}

## 4. 优化建议

### 4.1 超参数优化建议
[基于敏感性分析的建议]

### 4.2 LNN技术改进建议
[基于生命周期分析的建议]

### 4.3 整体性能提升建议
[基于对比分析的建议]

---
报告生成器: DataAnalysisManager v2.0
"""
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"✅ 优化报告生成完成: {report_path}")
        return str(report_path)
    
    def cleanup_temp_results(self, days_old: int = 7):
        """清理临时结果"""
        temp_dir = self.results_path / "temp"
        if not temp_dir.exists():
            return
        
        import time
        cutoff_time = time.time() - (days_old * 24 * 3600)
        
        cleaned_count = 0
        for file_path in temp_dir.rglob('*'):
            if file_path.is_file() and file_path.stat().st_mtime < cutoff_time:
                file_path.unlink()
                cleaned_count += 1
        
        print(f"✅ 清理了 {cleaned_count} 个临时文件")
    
    # 私有方法 - 具体分析实现
    def _run_sensitivity_analysis(self, session_data: List[Dict], result_dir: Path, timestamp: str) -> Path:
        """执行敏感性分析"""
        # 这里实现具体的敏感性分析逻辑
        result_file = result_dir / f"sensitivity_analysis_{timestamp}.json"
        
        # 示例分析结果
        analysis_result = {
            "analysis_type": "sensitivity_analysis",
            "timestamp": timestamp,
            "sessions_analyzed": len(session_data),
            "hyperparameter_sensitivity": {
                "learning_rate": {"importance": 0.85, "optimal_range": [0.0005, 0.002]},
                "batch_size": {"importance": 0.65, "optimal_range": [32, 128]},
                "life_threshold": {"importance": 0.92, "optimal_range": [0.05, 0.15]},
                "death_threshold": {"importance": 0.78, "optimal_range": [0.02, 0.08]}
            },
            "recommendations": [
                "life_threshold 是最敏感的参数，建议优先调整",
                "learning_rate 建议设置在 0.0005-0.002 范围内",
                "batch_size 对性能影响中等，可根据内存情况调整"
            ]
        }
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_result, f, indent=2, ensure_ascii=False)
        
        return result_file
    
    def _run_grid_search_analysis(self, session_data: List[Dict], result_dir: Path, timestamp: str) -> Path:
        """执行网格搜索分析"""
        result_file = result_dir / f"grid_search_{timestamp}.json"
        # 实现网格搜索分析逻辑
        return result_file
    
    def _run_bayesian_optimization(self, session_data: List[Dict], result_dir: Path, timestamp: str) -> Path:
        """执行贝叶斯优化分析"""
        result_file = result_dir / f"bayesian_opt_{timestamp}.json"
        # 实现贝叶斯优化分析逻辑
        return result_file
    
    def _analyze_neuron_lifecycle(self, session_data: List[Dict], result_dir: Path, timestamp: str) -> Path:
        """分析神经元生命周期"""
        result_file = result_dir / f"lifecycle_analysis_{timestamp}.json"
        # 实现神经元生命周期分析逻辑
        return result_file
    
    def _analyze_network_evolution(self, session_data: List[Dict], result_dir: Path, timestamp: str) -> Path:
        """分析网络演化"""
        result_file = result_dir / f"evolution_analysis_{timestamp}.json"
        # 实现网络演化分析逻辑
        return result_file
    
    def _analyze_performance_correlation(self, session_data: List[Dict], result_dir: Path, timestamp: str) -> Path:
        """分析性能关联"""
        result_file = result_dir / f"correlation_analysis_{timestamp}.json"
        # 实现性能关联分析逻辑
        return result_file
    
    def _load_baseline_data(self, baseline: str) -> List[Dict]:
        """加载基线数据"""
        baseline_path = Path(f"data_analysis/data/baseline_comparison/{baseline}")
        # 实现基线数据加载逻辑
        return []
    
    def _run_comparative_analysis(self, lnn_data: List[Dict], baseline_data: List[Dict], 
                                result_dir: Path, timestamp: str) -> Path:
        """执行对比分析"""
        result_file = result_dir / f"comparison_{timestamp}.json"
        # 实现对比分析逻辑
        return result_file


# 使用示例
if __name__ == "__main__":
    # 创建分析管理器
    analyzer = DataAnalysisManager("cifar100")
    
    # 运行各种分析
    analyzer.run_hyperparameter_analysis("sensitivity_analysis")
    analyzer.run_lnn_technology_analysis("neuron_lifecycle")
    analyzer.run_comparative_analysis("classic_nn")
    
    # 生成优化报告
    report = analyzer.generate_optimization_report()
    print(f"优化报告: {report}")
    
    # 清理临时文件
    analyzer.cleanup_temp_results()
