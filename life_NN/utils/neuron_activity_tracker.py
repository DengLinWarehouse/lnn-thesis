"""
神经元活动跟踪器

用于跟踪和统计神经元级的生命变化，定期输出统计信息

作者：DengLinWarehouse
"""
from typing import Dict, List, Any, Optional, Tuple
import time
import torch
from collections import defaultdict, deque


class NeuronActivityTracker:
    """神经元活动跟踪器"""
    
    def __init__(self, report_interval_steps: int = 500, history_window: int = 10):
        """
        初始化跟踪器
        
        参数:
            report_interval_steps: 报告间隔步数
            history_window: 历史窗口大小
        """
        self.report_interval_steps = report_interval_steps
        self.history_window = history_window
        
        # 跟踪数据
        self.last_report_step = 0
        self.layer_stats_history = defaultdict(lambda: deque(maxlen=history_window))
        self.cumulative_changes = defaultdict(lambda: {'deaths': 0, 'births': 0})
        self.period_changes = defaultdict(lambda: {'deaths': 0, 'births': 0})
        
        # 初始状态记录
        self.initial_stats = {}
        self.last_stats = {}
        
        # 性能统计
        self.report_times = deque(maxlen=20)
    
    def initialize_tracking(self, network, step: int = 0):
        """初始化跟踪"""
        try:
            current_stats = self._collect_network_stats(network)
            self.initial_stats = current_stats.copy()
            self.last_stats = current_stats.copy()
            self.last_report_step = step
            
            # 记录初始状态
            total_neurons = sum(stats['total'] for stats in current_stats.values())
            alive_neurons = sum(stats['alive'] for stats in current_stats.values())
            
            print(f"Neuron activity tracker started")
            print(f"    Initial status: {alive_neurons}/{total_neurons} neurons active ({alive_neurons/total_neurons:.1%})")
            print(f"    Report interval: every {self.report_interval_steps} steps")
            
        except Exception as e:
            print(f"Warning: Neuron tracker initialization failed: {e}")
    
    def update_and_check_report(self, network, current_step: int) -> bool:
        """更新统计并检查是否需要报告"""
        try:
            # 收集当前统计
            current_stats = self._collect_network_stats(network)
            
            # 计算变化
            self._calculate_changes(current_stats)
            
            # 更新历史
            for layer_name, stats in current_stats.items():
                self.layer_stats_history[layer_name].append({
                    'step': current_step,
                    'alive': stats['alive'],
                    'total': stats['total'],
                    'life_mean': stats['life_mean'],
                    'life_std': stats['life_std']
                })
            
            # 检查是否需要报告
            if current_step - self.last_report_step >= self.report_interval_steps:
                self._generate_report(current_step)
                self.last_report_step = current_step
                return True
            
            # 更新last_stats
            self.last_stats = current_stats.copy()
            return False
            
        except Exception as e:
            print(f"⚠️ 神经元跟踪更新失败: {e}")
            return False
    
    def _collect_network_stats(self, network) -> Dict[str, Dict[str, Any]]:
        """收集网络统计信息"""
        stats = {}
        
        try:
            for i, layer in enumerate(network.layers):
                layer_name = f"layer_{i}"
                
                # 递归查找LifeLinear层
                life_layer = self._find_life_layer(layer)
                
                if life_layer is not None:
                    # 生命层统计
                    total_neurons = len(life_layer.life)
                    alive_mask = life_layer.alive_mask
                    alive_neurons = alive_mask.sum().item()
                    
                    if alive_neurons > 0:
                        life_values = life_layer.life[alive_mask]
                        life_mean = life_values.mean().item()
                        # 修复：当所有生命值相同时，标准差为0而非nan
                        if alive_neurons == 1:
                            life_std = 0.0
                        else:
                            std_val = life_values.std().item()
                            life_std = 0.0 if (torch.isnan(torch.tensor(std_val)) or std_val != std_val) else std_val
                    else:
                        life_mean = 0.0
                        life_std = 0.0
                    
                    stats[layer_name] = {
                        'total': total_neurons,
                        'alive': alive_neurons,
                        'life_mean': life_mean,
                        'life_std': life_std,
                        'layer_type': f"{layer.__class__.__name__}({life_layer.__class__.__name__})"
                    }
                elif hasattr(layer, 'out_features'):
                    # 普通线性层
                    stats[layer_name] = {
                        'total': layer.out_features,
                        'alive': layer.out_features,
                        'life_mean': 1.0,
                        'life_std': 0.0,
                        'layer_type': layer.__class__.__name__
                    }
                elif hasattr(layer, 'out_channels'):
                    # 普通卷积层
                    stats[layer_name] = {
                        'total': layer.out_channels,
                        'alive': layer.out_channels,
                        'life_mean': 1.0,
                        'life_std': 0.0,
                        'layer_type': layer.__class__.__name__
                    }
        
        except Exception as e:
            print(f"⚠️ 收集网络统计失败: {e}")
        
        return stats
    
    def _find_life_layer(self, module):
        """递归查找LifeLinear或LifeConv2d层"""
        # 直接检查当前模块
        if hasattr(module, 'life') and hasattr(module, 'alive_mask'):
            return module
        
        # 递归查找子模块
        for child in module.children():
            life_layer = self._find_life_layer(child)
            if life_layer is not None:
                return life_layer
        
        return None
    
    def _calculate_changes(self, current_stats: Dict[str, Dict[str, Any]]):
        """计算变化"""
        for layer_name, current in current_stats.items():
            if layer_name in self.last_stats:
                last = self.last_stats[layer_name]
                
                # 计算死亡和新生
                alive_change = current['alive'] - last['alive']
                total_change = current['total'] - last['total']
                
                if alive_change < 0:
                    # 神经元死亡
                    deaths = abs(alive_change)
                    self.period_changes[layer_name]['deaths'] += deaths
                    self.cumulative_changes[layer_name]['deaths'] += deaths
                
                if total_change > 0:
                    # 神经元新生（总数增加）
                    births = total_change
                    self.period_changes[layer_name]['births'] += births
                    self.cumulative_changes[layer_name]['births'] += births
                elif alive_change > 0 and total_change == 0:
                    # 神经元复活（总数不变但活跃数增加）
                    revivals = alive_change
                    self.period_changes[layer_name]['births'] += revivals
                    self.cumulative_changes[layer_name]['births'] += revivals
    
    def _generate_report(self, current_step: int):
        """生成报告"""
        start_time = time.time()
        
        try:
            print(f"\n📊 神经元活动统计报告 (Step {current_step})")
            print("=" * 60)
            
            # 计算总体统计
            total_period_deaths = sum(changes['deaths'] for changes in self.period_changes.values())
            total_period_births = sum(changes['births'] for changes in self.period_changes.values())
            total_cumulative_deaths = sum(changes['deaths'] for changes in self.cumulative_changes.values())
            total_cumulative_births = sum(changes['births'] for changes in self.cumulative_changes.values())
            
            # 显示周期统计
            if total_period_deaths > 0 or total_period_births > 0:
                print(f"🔄 本周期变化 (过去 {self.report_interval_steps} 步):")
                print(f"    💀 死亡: {total_period_deaths} 个神经元")
                print(f"    🌱 新生: {total_period_births} 个神经元")
                print(f"    📈 净变化: {total_period_births - total_period_deaths:+d} 个神经元")
                print()
            
            # 显示累积统计
            if total_cumulative_deaths > 0 or total_cumulative_births > 0:
                print(f"📈 累积变化 (自训练开始):")
                print(f"    💀 总死亡: {total_cumulative_deaths} 个神经元")
                print(f"    🌱 总新生: {total_cumulative_births} 个神经元")
                print(f"    📊 净变化: {total_cumulative_births - total_cumulative_deaths:+d} 个神经元")
                print()
            
            # 显示各层详细统计
            self._report_layer_details()
            
            # 显示网络健康状况
            self._report_network_health()
            
            # 清空周期统计
            self.period_changes.clear()
            
            print("=" * 60)
            
        except Exception as e:
            print(f"⚠️ 生成报告失败: {e}")
        
        finally:
            # 记录报告时间
            report_time = time.time() - start_time
            self.report_times.append(report_time)
    
    def _report_layer_details(self):
        """报告各层详细统计"""
        print("🔍 各层活动详情:")
        
        for layer_name, history in self.layer_stats_history.items():
            if len(history) < 2:
                continue
            
            current = history[-1]
            previous = history[0] if len(history) == 1 else history[-2]
            
            # 计算变化
            alive_change = current['alive'] - previous['alive']
            total_change = current['total'] - previous['total']
            life_change = current['life_mean'] - previous['life_mean']
            
            # 获取周期变化
            period_deaths = self.period_changes[layer_name]['deaths']
            period_births = self.period_changes[layer_name]['births']
            
            if period_deaths > 0 or period_births > 0 or abs(life_change) > 0.01:
                layer_type = current.get('layer_type', 'Unknown')
                alive_ratio = current['alive'] / current['total'] if current['total'] > 0 else 0.0
                
                print(f"    🧠 {layer_name} ({layer_type}):")
                print(f"        活跃: {current['alive']}/{current['total']} ({alive_ratio:.1%})")
                print(f"        生命值: {current['life_mean']:.3f} ± {current['life_std']:.3f}")
                
                if period_deaths > 0:
                    print(f"        💀 本周期死亡: {period_deaths} 个")
                if period_births > 0:
                    print(f"        🌱 本周期新生: {period_births} 个")
                if abs(life_change) > 0.01:
                    print(f"        📊 生命值变化: {life_change:+.3f}")
                print()
    
    def _report_network_health(self):
        """报告网络健康状况"""
        try:
            if not self.layer_stats_history:
                return
            
            # 计算网络整体健康指标
            total_neurons = 0
            alive_neurons = 0
            life_values = []
            
            for layer_name, history in self.layer_stats_history.items():
                if history:
                    current = history[-1]
                    total_neurons += current['total']
                    alive_neurons += current['alive']
                    if current['life_mean'] > 0:
                        life_values.append(current['life_mean'])
            
            if total_neurons > 0:
                network_vitality = alive_neurons / total_neurons
                avg_life = sum(life_values) / len(life_values) if life_values else 0.0
                
                print("🌟 网络健康状况:")
                print(f"    💪 网络活力: {alive_neurons}/{total_neurons} ({network_vitality:.1%})")
                print(f"    ❤️ 平均生命值: {avg_life:.3f}")
                
                # 健康评级
                if network_vitality >= 0.9 and avg_life >= 0.8:
                    health_status = "优秀 🟢"
                elif network_vitality >= 0.8 and avg_life >= 0.6:
                    health_status = "良好 🟡"
                elif network_vitality >= 0.7 and avg_life >= 0.4:
                    health_status = "一般 🟠"
                else:
                    health_status = "需要关注 🔴"
                
                print(f"    🏥 健康评级: {health_status}")
                print()
        
        except Exception as e:
            print(f"⚠️ 网络健康评估失败: {e}")
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """获取摘要统计"""
        try:
            total_cumulative_deaths = sum(changes['deaths'] for changes in self.cumulative_changes.values())
            total_cumulative_births = sum(changes['births'] for changes in self.cumulative_changes.values())
            
            # 计算网络活力（传统方式：存活率）
            total_neurons = 0
            alive_neurons = 0
            for history in self.layer_stats_history.values():
                if history:
                    current = history[-1]
                    total_neurons += current['total']
                    alive_neurons += current['alive']
            
            survival_rate = alive_neurons / total_neurons if total_neurons > 0 else 0.0
            
            # 尝试计算真实活力（考虑生命值质量）
            true_vitality = survival_rate  # 默认与存活率相同
            try:
                from life_NN.utils.true_vitality_calculator import compute_true_vitality
                if hasattr(self, 'model') and self.model is not None:
                    metrics = compute_true_vitality(self.model)
                    true_vitality = metrics['true_vitality']
            except:
                pass  # 如果计算失败，使用默认值
            
            return {
                'cumulative_deaths': total_cumulative_deaths,
                'cumulative_births': total_cumulative_births,
                'net_change': total_cumulative_births - total_cumulative_deaths,
                'survival_rate': survival_rate,  # 重命名：明确是存活率
                'network_vitality': true_vitality,  # 真实活力
                'total_neurons': total_neurons,
                'alive_neurons': alive_neurons,
                'avg_report_time': sum(self.report_times) / len(self.report_times) if self.report_times else 0.0
            }
        
        except Exception as e:
            print(f"⚠️ 获取摘要统计失败: {e}")
            return {}
