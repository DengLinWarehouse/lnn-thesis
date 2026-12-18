import torch


def test_import_models():
    from src.models.lnn import LifeResNet50, SparseLifeResNet50, UnifiedLifeResNet50

    assert LifeResNet50 is not None
    assert SparseLifeResNet50 is not None
    assert UnifiedLifeResNet50 is not None


@torch.no_grad()
def test_forward_unified_resnet50_smoke():
    from src.models.lnn import UnifiedLifeResNet50

    model = UnifiedLifeResNet50(num_classes=3, in_channels=3)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    assert y.shape == (2, 3)


def test_import_monitoring():
    from src.models.lnn import (
        TopologyMetricsCalculator,
        GradientFlowMonitor,
        MitosisTracker,
        LayerCouplingAnalyzer,
    )

    assert TopologyMetricsCalculator is not None
    assert GradientFlowMonitor is not None
    assert MitosisTracker is not None
    assert LayerCouplingAnalyzer is not None

