"""
交互式实验数据分析仪表板

提供生命神经网络实验数据的交互式可视化和分析功能，包括：
1. 多种子实验结果的聚合分析
2. 超参数优化的决策支持
3. LNN与经典NN的性能对比
4. 实时的实验监控和异常检测

主要功能：
- 交互式图表和数据探索
- 自动化的统计分析和显著性检验
- 超参数敏感性分析
- 实验配置推荐系统
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class InteractiveDashboard:
    """交互式实验数据分析仪表板"""
    
    def __init__(self):
        """初始化仪表板"""
        self.data_dir = Path("historical_data_analysis")
        self.life_nn_dir = self.data_dir / "life_NN_experiments"
        self.classic_nn_dir = self.data_dir / "classic_NN_experiments"
        self.cleaned_dir = self.data_dir / "cleaned"
        
        # 缓存数据
        self.cached_data = {}
        self.last_update = {}
        
        # 配置Streamlit页面
        st.set_page_config(
            page_title="LNN实验分析仪表板",
            page_icon="🧠",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def load_data(self, force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
        """加载实验数据"""
        data = {}
        
        # 检查是否需要刷新缓存
        for task in ['cifar100', 'ptb', 'creditcardfraud']:
            life_file = self.life_nn_dir / f"{task}_experiments.csv"
            classic_file = self.classic_nn_dir / f"{task}_experiments.csv"
            
            if force_refresh or task not in self.cached_data:
                # 加载LNN数据
                if life_file.exists():
                    life_df = pd.read_csv(life_file)
                    life_df['model_type'] = 'LNN'
                    data[f"{task}_lnn"] = life_df
                
                # 加载经典NN数据
                if classic_file.exists():
                    classic_df = pd.read_csv(classic_file)
                    classic_df['model_type'] = 'Classic NN'
                    data[f"{task}_classic"] = classic_df
                
                # 合并数据
                if f"{task}_lnn" in data and f"{task}_classic" in data:
                    combined_df = pd.concat([data[f"{task}_lnn"], data[f"{task}_classic"]], 
                                          ignore_index=True)
                    data[task] = combined_df
                elif f"{task}_lnn" in data:
                    data[task] = data[f"{task}_lnn"]
                elif f"{task}_classic" in data:
                    data[task] = data[f"{task}_classic"]
                
                self.cached_data[task] = data.get(task)
                self.last_update[task] = datetime.now()
        
        return self.cached_data
    
    def create_performance_comparison(self, data: Dict[str, pd.DataFrame], task: str) -> go.Figure:
        """创建性能对比图表"""
        if task not in data or data[task] is None:
            return go.Figure().add_annotation(text="暂无数据", xref="paper", yref="paper", 
                                            x=0.5, y=0.5, showarrow=False)
        
        df = data[task]
        
        # 确定性能指标
        if task == 'cifar100':
            metric = 'best_val_accuracy'
            metric_name = '最佳验证准确率 (%)'
        elif task == 'ptb':
            metric = 'best_val_perplexity'
            metric_name = '最佳验证困惑度'
        elif task == 'creditcardfraud':
            metric = 'best_val_auc'
            metric_name = '最佳验证AUC (%)'
        else:
            return go.Figure()
        
        if metric not in df.columns:
            return go.Figure().add_annotation(text=f"缺少指标: {metric}", xref="paper", yref="paper", 
                                            x=0.5, y=0.5, showarrow=False)
        
        # 创建箱线图
        fig = go.Figure()
        
        for model_type in df['model_type'].unique():
            model_data = df[df['model_type'] == model_type][metric].dropna()
            
            fig.add_trace(go.Box(
                y=model_data,
                name=model_type,
                boxpoints='all',
                jitter=0.3,
                pointpos=-1.8,
                marker=dict(size=8),
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title=f"{task.upper()} - {metric_name}对比",
            yaxis_title=metric_name,
            xaxis_title="模型类型",
            showlegend=False,
            height=500
        )
        
        return fig
    
    def create_training_curves(self, data: Dict[str, pd.DataFrame], task: str) -> go.Figure:
        """创建训练曲线对比"""
        if task not in data or data[task] is None:
            return go.Figure().add_annotation(text="暂无数据", xref="paper", yref="paper", 
                                            x=0.5, y=0.5, showarrow=False)
        
        df = data[task]
        
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('训练损失', '验证准确率', '参数数量变化', '训练时间'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        colors = {'LNN': '#FF6B6B', 'Classic NN': '#4ECDC4'}
        
        for model_type in df['model_type'].unique():
            model_data = df[df['model_type'] == model_type]
            color = colors.get(model_type, '#999999')
            
            # 训练损失
            if 'avg_loss' in model_data.columns:
                fig.add_trace(
                    go.Scatter(x=model_data.index, y=model_data['avg_loss'], 
                             name=f'{model_type} - 损失', line=dict(color=color)),
                    row=1, col=1
                )
            
            # 验证准确率
            if 'avg_val_accuracy' in model_data.columns:
                fig.add_trace(
                    go.Scatter(x=model_data.index, y=model_data['avg_val_accuracy'], 
                             name=f'{model_type} - 准确率', line=dict(color=color, dash='dash')),
                    row=1, col=2
                )
            
            # 参数数量变化（仅LNN）
            if model_type == 'LNN' and 'total_final_neurons' in model_data.columns:
                fig.add_trace(
                    go.Scatter(x=model_data.index, y=model_data['total_final_neurons'], 
                             name='LNN - 神经元数', line=dict(color=color, dash='dot')),
                    row=2, col=1
                )
            
            # 训练时间
            if 'avg_step_time_ms' in model_data.columns:
                fig.add_trace(
                    go.Scatter(x=model_data.index, y=model_data['avg_step_time_ms'], 
                             name=f'{model_type} - 步时', line=dict(color=color, dash='dashdot')),
                    row=2, col=2
                )
        
        fig.update_layout(height=800, title_text=f"{task.upper()} 训练过程分析")
        return fig
    
    def create_hyperparameter_analysis(self, data: Dict[str, pd.DataFrame], task: str) -> go.Figure:
        """创建超参数分析图表"""
        if task not in data or data[task] is None:
            return go.Figure()
        
        df = data[task]
        lnn_data = df[df['model_type'] == 'LNN'].copy()
        
        if lnn_data.empty:
            return go.Figure().add_annotation(text="暂无LNN数据", xref="paper", yref="paper", 
                                            x=0.5, y=0.5, showarrow=False)
        
        # 选择关键超参数
        hyperparam_cols = ['learning_rate', 'death_threshold', 'surgery_interval_steps', 
                          'kill_fraction_max', 'per_layer_fraction']
        available_cols = [col for col in hyperparam_cols if col in lnn_data.columns]
        
        if not available_cols:
            return go.Figure().add_annotation(text="暂无超参数数据", xref="paper", yref="paper", 
                                            x=0.5, y=0.5, showarrow=False)
        
        # 确定目标指标
        if task == 'cifar100':
            target_metric = 'best_val_accuracy'
        elif task == 'ptb':
            target_metric = 'best_val_perplexity'
        elif task == 'creditcardfraud':
            target_metric = 'best_val_auc'
        else:
            return go.Figure()
        
        if target_metric not in lnn_data.columns:
            return go.Figure()
        
        # 创建相关性热力图
        corr_data = lnn_data[available_cols + [target_metric]].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_data.values,
            x=corr_data.columns,
            y=corr_data.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_data.round(3).values,
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=f"{task.upper()} - 超参数相关性分析",
            height=500
        )
        
        return fig
    
    def create_statistical_summary(self, data: Dict[str, pd.DataFrame], task: str) -> pd.DataFrame:
        """创建统计摘要表"""
        if task not in data or data[task] is None:
            return pd.DataFrame()
        
        df = data[task]
        
        # 确定关键指标
        if task == 'cifar100':
            metrics = ['best_val_accuracy', 'avg_step_time_ms', 'max_cuda_mem_bytes_peak']
        elif task == 'ptb':
            metrics = ['best_val_perplexity', 'avg_step_time_ms', 'max_cuda_mem_bytes_peak']
        elif task == 'creditcardfraud':
            metrics = ['best_val_auc', 'avg_step_time_ms', 'max_cuda_mem_bytes_peak']
        else:
            return pd.DataFrame()
        
        available_metrics = [m for m in metrics if m in df.columns]
        
        if not available_metrics:
            return pd.DataFrame()
        
        # 按模型类型分组统计
        summary_stats = []
        
        for model_type in df['model_type'].unique():
            model_data = df[df['model_type'] == model_type]
            
            for metric in available_metrics:
                metric_data = model_data[metric].dropna()
                if len(metric_data) > 0:
                    stats_row = {
                        '模型类型': model_type,
                        '指标': metric,
                        '样本数': len(metric_data),
                        '均值': metric_data.mean(),
                        '标准差': metric_data.std(),
                        '最小值': metric_data.min(),
                        '最大值': metric_data.max(),
                        '中位数': metric_data.median()
                    }
                    summary_stats.append(stats_row)
        
        return pd.DataFrame(summary_stats)
    
    def perform_significance_test(self, data: Dict[str, pd.DataFrame], task: str, metric: str) -> Dict[str, Any]:
        """执行统计显著性检验"""
        if task not in data or data[task] is None:
            return {}
        
        df = data[task]
        
        if metric not in df.columns:
            return {}
        
        lnn_data = df[df['model_type'] == 'LNN'][metric].dropna()
        classic_data = df[df['model_type'] == 'Classic NN'][metric].dropna()
        
        if len(lnn_data) == 0 or len(classic_data) == 0:
            return {}
        
        # 执行t检验
        t_stat, p_value = stats.ttest_ind(lnn_data, classic_data)
        
        # 计算效应量 (Cohen's d)
        pooled_std = np.sqrt(((len(lnn_data) - 1) * lnn_data.var() + 
                             (len(classic_data) - 1) * classic_data.var()) / 
                            (len(lnn_data) + len(classic_data) - 2))
        cohens_d = (lnn_data.mean() - classic_data.mean()) / pooled_std
        
        return {
            'lnn_mean': lnn_data.mean(),
            'lnn_std': lnn_data.std(),
            'lnn_n': len(lnn_data),
            'classic_mean': classic_data.mean(),
            'classic_std': classic_data.std(),
            'classic_n': len(classic_data),
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significant': p_value < 0.05,
            'effect_size': 'small' if abs(cohens_d) < 0.5 else 'medium' if abs(cohens_d) < 0.8 else 'large'
        }
    
    def run_dashboard(self):
        """运行交互式仪表板"""
        st.title("🧠 生命神经网络实验分析仪表板")
        st.markdown("---")
        
        # 侧边栏控制
        st.sidebar.title("控制面板")
        
        # 数据刷新
        if st.sidebar.button("刷新数据"):
            self.cached_data = {}
            st.experimental_rerun()
        
        # 加载数据
        data = self.load_data()
        
        # 任务选择
        available_tasks = [task for task in ['cifar100', 'ptb', 'creditcardfraud'] 
                          if task in data and data[task] is not None]
        
        if not available_tasks:
            st.error("暂无可用的实验数据")
            return
        
        selected_task = st.sidebar.selectbox("选择任务", available_tasks)
        
        # 分析类型选择
        analysis_type = st.sidebar.selectbox(
            "分析类型",
            ["性能对比", "训练过程", "超参数分析", "统计摘要", "显著性检验"]
        )
        
        # 主要内容区域
        if analysis_type == "性能对比":
            st.header(f"{selected_task.upper()} - 性能对比分析")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = self.create_performance_comparison(data, selected_task)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("数据概览")
                if selected_task in data and data[selected_task] is not None:
                    df = data[selected_task]
                    st.write(f"总实验数: {len(df)}")
                    st.write(f"LNN实验数: {len(df[df['model_type'] == 'LNN'])}")
                    st.write(f"经典NN实验数: {len(df[df['model_type'] == 'Classic NN'])}")
                    
                    # 最新实验时间
                    if 'timestamp' in df.columns:
                        latest_time = pd.to_datetime(df['timestamp']).max()
                        st.write(f"最新实验: {latest_time.strftime('%Y-%m-%d %H:%M')}")
        
        elif analysis_type == "训练过程":
            st.header(f"{selected_task.upper()} - 训练过程分析")
            fig = self.create_training_curves(data, selected_task)
            st.plotly_chart(fig, use_container_width=True)
        
        elif analysis_type == "超参数分析":
            st.header(f"{selected_task.upper()} - 超参数分析")
            fig = self.create_hyperparameter_analysis(data, selected_task)
            st.plotly_chart(fig, use_container_width=True)
        
        elif analysis_type == "统计摘要":
            st.header(f"{selected_task.upper()} - 统计摘要")
            summary_df = self.create_statistical_summary(data, selected_task)
            if not summary_df.empty:
                st.dataframe(summary_df, use_container_width=True)
            else:
                st.warning("暂无统计数据")
        
        elif analysis_type == "显著性检验":
            st.header(f"{selected_task.upper()} - 统计显著性检验")
            
            # 指标选择
            if selected_task in data and data[selected_task] is not None:
                df = data[selected_task]
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                
                if numeric_cols:
                    selected_metric = st.selectbox("选择指标", numeric_cols)
                    
                    test_results = self.perform_significance_test(data, selected_task, selected_metric)
                    
                    if test_results:
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("LNN结果")
                            st.metric("均值", f"{test_results['lnn_mean']:.4f}")
                            st.metric("标准差", f"{test_results['lnn_std']:.4f}")
                            st.metric("样本数", test_results['lnn_n'])
                        
                        with col2:
                            st.subheader("经典NN结果")
                            st.metric("均值", f"{test_results['classic_mean']:.4f}")
                            st.metric("标准差", f"{test_results['classic_std']:.4f}")
                            st.metric("样本数", test_results['classic_n'])
                        
                        st.subheader("统计检验结果")
                        col3, col4, col5 = st.columns(3)
                        
                        with col3:
                            st.metric("t统计量", f"{test_results['t_statistic']:.4f}")
                        
                        with col4:
                            st.metric("p值", f"{test_results['p_value']:.4f}")
                            if test_results['significant']:
                                st.success("统计显著 (p < 0.05)")
                            else:
                                st.warning("不显著 (p ≥ 0.05)")
                        
                        with col5:
                            st.metric("Cohen's d", f"{test_results['cohens_d']:.4f}")
                            st.info(f"效应量: {test_results['effect_size']}")
                    else:
                        st.warning("无法执行统计检验，数据不足")
                else:
                    st.warning("暂无数值型指标")
            else:
                st.warning("暂无数据")
        
        # 页脚信息
        st.markdown("---")
        st.markdown(f"**最后更新时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def main():
    """主函数"""
    dashboard = InteractiveDashboard()
    dashboard.run_dashboard()


if __name__ == "__main__":
    main()
