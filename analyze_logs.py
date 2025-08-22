
import json
import matplotlib.pyplot as plt
import numpy as np # Import numpy
from pathlib import Path # Import Path

def load_log_data(filepath):
    """
    加载 JSON 格式的训练日志数据。
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"成功加载日志文件: {filepath}")
        print(f"数据条目数: {len(data)}")
        return data
    except FileNotFoundError:
        print(f"错误：文件未找到 - {filepath}")
        return None
    except json.JSONDecodeError:
        print(f"错误：无法解析 JSON 文件 - {filepath}")
        return None

def analyze_and_plot(lnn_log_path, classic_log_path=None):
    """
    分析并绘制 LNN 模型和经典神经网络模型的训练日志。
    """
    lnn_data = load_log_data(lnn_log_path)
    if lnn_data is None:
        return

    classic_data = None
    if classic_log_path:
        classic_data = load_log_data(classic_log_path)

    epochs_lnn = [entry['epoch'] + 1 for entry in lnn_data if 'val_top1' in entry and entry['val_top1'] != -1.0]
    val_top1_lnn = [entry['val_top1'] * 100 for entry in lnn_data if 'val_top1' in entry and entry['val_top1'] != -1.0]
    loss_lnn = [entry['loss'] for entry in lnn_data]

    plt.figure(figsize=(15, 6))

    # Plot Validation Top-1 Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_lnn, val_top1_lnn, label='LNN Val Top-1 Accuracy')
    if classic_data:
        epochs_classic = [entry['epoch'] + 1 for entry in classic_data if 'val_top1' in entry and entry['val_top1'] != -1.0]
        val_top1_classic = [entry['val_top1'] * 100 for entry in classic_data if 'val_top1' in entry and entry['val_top1'] != -1.0]
        plt.plot(epochs_classic, val_top1_classic, label='Classic NN Val Top-1 Accuracy')
    plt.title('Validation Top-1 Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Top-1 Accuracy (%)')
    plt.legend()
    plt.grid(True)

    # Plot Training Loss
    plt.subplot(1, 2, 2)
    plt.plot([i for i in range(len(loss_lnn))], loss_lnn, label='LNN Training Loss', alpha=0.8)
    if classic_data:
        loss_classic = [entry['loss'] for entry in classic_data]
        plt.plot([i for i in range(len(loss_classic))], loss_classic, label='Classic NN Training Loss', alpha=0.8)
    plt.title('Training Loss over Steps')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # Prepare for statistical summary
    summary_data = {
        "lnn_model": {},
        "classic_nn_model": {}
    }

    # Calculate LNN stats
    if lnn_data:
        summary_data["lnn_model"]["total_log_entries"] = len(lnn_data)
        if val_top1_lnn:
            summary_data["lnn_model"]["final_val_top1_accuracy"] = val_top1_lnn[-1]
            summary_data["lnn_model"]["best_val_top1_accuracy"] = max(val_top1_lnn)
            summary_data["lnn_model"]["avg_val_top1_accuracy"] = np.mean(val_top1_lnn).item()
        if loss_lnn:
            summary_data["lnn_model"]["final_loss"] = loss_lnn[-1]
            summary_data["lnn_model"]["min_loss"] = min(loss_lnn)
            summary_data["lnn_model"]["avg_loss"] = np.mean(loss_lnn).item()

        # LNN Specific Stats (if available)
        lnn_stats_epochs = [entry['epoch'] + 1 for entry in lnn_data if 'lnn_stats' in entry and entry['lnn_stats']]
        if lnn_stats_epochs:
            print("\n--- LNN Specific Stats ---")
            # Collect LNN stats for plotting
            fc_layers = sorted(list(set([k.split('_')[0] for entry in lnn_data if 'lnn_stats' in entry for k in entry['lnn_stats'].keys() if '_out_features' in k]))) # Dynamically find fc layers
            
            for i, fc_layer in enumerate(fc_layers):
                out_features = [entry['lnn_stats'][f'{fc_layer}_out_features'] for entry in lnn_data if 'lnn_stats' in entry and f'{fc_layer}_out_features' in entry['lnn_stats']]
                life_mean = [entry['lnn_stats'][f'{fc_layer}_life_mean'] for entry in lnn_data if 'lnn_stats' in entry and f'{fc_layer}_life_mean' in entry['lnn_stats']]
                life_std = [entry['lnn_stats'][f'{fc_layer}_life_std'] for entry in lnn_data if 'lnn_stats' in entry and f'{fc_layer}_life_std' in entry['lnn_stats']]
                
                if out_features:
                    summary_data["lnn_model"][f'{fc_layer}_initial_out_features'] = out_features[0]
                    summary_data["lnn_model"][f'{fc_layer}_final_out_features'] = out_features[-1]
                    summary_data["lnn_model"][f'{fc_layer}_min_out_features'] = min(out_features)
                    summary_data["lnn_model"][f'{fc_layer}_max_out_features'] = max(out_features)
                    summary_data["lnn_model"][f'{fc_layer}_avg_life_mean'] = np.mean(life_mean).item()
                    summary_data["lnn_model"][f'{fc_layer}_final_life_mean'] = life_mean[-1]
                    summary_data["lnn_model"][f'{fc_layer}_avg_life_std'] = np.mean(life_std).item()
                    summary_data["lnn_model"][f'{fc_layer}_final_life_std'] = life_std[-1]

                    # Plot Out Features
                    plt.subplot(len(fc_layers), 3, i*3 + 1)
                    plt.plot(lnn_stats_epochs[:len(out_features)], out_features, label=f'{fc_layer} Out Features')
                    plt.title(f'{fc_layer} Out Features')
                    plt.xlabel('Epoch')
                    plt.ylabel('Number of Neurons')
                    plt.grid(True)
                    plt.legend()

                    # Plot Life Mean
                    plt.subplot(len(fc_layers), 3, i*3 + 2)
                    plt.plot(lnn_stats_epochs[:len(life_mean)], life_mean, label=f'{fc_layer} Life Mean')
                    plt.title(f'{fc_layer} Life Mean')
                    plt.xlabel('Epoch')
                    plt.ylabel('Average Life Score')
                    plt.grid(True)
                    plt.legend()

                    # Plot Life Std
                    plt.subplot(len(fc_layers), 3, i*3 + 3)
                    plt.plot(lnn_stats_epochs[:len(life_std)], life_std, label=f'{fc_layer} Life Std')
                    plt.title(f'{fc_layer} Life Std')
                    plt.xlabel('Epoch')
                    plt.ylabel('Life Score Std Dev')
                    plt.grid(True)
                    plt.legend()

            plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
            plt.show()
        else:
            print("LNN specific stats not found in log data.")
    else:
        print("LNN log data not available for statistical analysis.")

    # Calculate Classic NN stats
    if classic_data:
        summary_data["classic_nn_model"]["total_log_entries"] = len(classic_data)
        epochs_classic = [entry['epoch'] + 1 for entry in classic_data if 'val_top1' in entry and entry['val_top1'] != -1.0]
        val_top1_classic = [entry['val_top1'] * 100 for entry in classic_data if 'val_top1' in entry and entry['val_top1'] != -1.0]
        loss_classic = [entry['loss'] for entry in classic_data]

        if val_top1_classic:
            summary_data["classic_nn_model"]["final_val_top1_accuracy"] = val_top1_classic[-1]
            summary_data["classic_nn_model"]["best_val_top1_accuracy"] = max(val_top1_classic)
            summary_data["classic_nn_model"]["avg_val_top1_accuracy"] = np.mean(val_top1_classic).item()
        if loss_classic:
            summary_data["classic_nn_model"]["final_loss"] = loss_classic[-1]
            summary_data["classic_nn_model"]["min_loss"] = min(loss_classic)
            summary_data["classic_nn_model"]["avg_loss"] = np.mean(loss_classic).item()
    else:
        print("Classic NN log data not available for statistical analysis.")

    # Save and print summary data
    summary_filepath = Path(lnn_log_path).parent / "analysis_summary.json"
    with open(summary_filepath, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=4)
    print(f"\n统计摘要已保存至: {summary_filepath}")
    print("\n--- 统计分析摘要 ---")
    print(json.dumps(summary_data, indent=4))


if __name__ == "__main__":
    LNN_LOG_PATH = "life_NN/experiments/cifar100/logs/training_data_0.json"
    CLASSIC_NN_LOG_PATH = "classic_NN/experiments/cifar100/logs/training_data_0.json" # Update this if your classic NN log path is different

    analyze_and_plot(LNN_LOG_PATH, CLASSIC_NN_LOG_PATH)
