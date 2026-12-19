# Life Neural Network

**Can a network keep learning after training? Can it grow when it needs capacity and shrink as it specializes?**

[Watch the five-minute story with English subtitles](https://www.youtube.com/watch?v=_fkFsVhLXrc) · [Watch on Bilibili](https://www.bilibili.com/video/BV11ZULzbEvr) · [Join the discussion](https://github.com/DengLinWarehouse/lnn-thesis/discussions/1)

This is my undergraduate research journey from a classroom question about small numbers to experiments with structural pruning in PyTorch. I started by removing neurons, then explored connections, synchronization across layers, and optimizer state migration. I applied those ideas to a three-class pneumonia image classification task using ResNet-50.

One experiment changed the design. Pruning connections across a whole layer left nearly every filter with a few surviving weights. Relaxing the deletion threshold caused a cascade. I then tried allocating more of the pruning budget to a small set of less important filters. The [diagnosis](application/docs/LNN_统一进化问题诊断与解决方案_v2.md) documents the failed alternatives. Reducing the number of active weights alone does not establish a speedup.

## Explore

- [Original motivation](journey/00-motivation.md), [development notes](journey/03-application.md) and [evidence limits](journey/04-evidence.md) are in Chinese.
- [History](journey/history.md) links 91 developmental commits across five source repositories. [Provenance](provenance/README.md) explains the archive branches and privacy edits.
- [Application](application/) contains the thesis-era implementation. [Configurations](application/src/configs/experiments/) include baselines and ablations.
- [Pruning core](afterword/pruning-core/) is the later extraction. Its [minimal example](afterword/pruning-core/examples/minimal_dpp_hybrid_resnet.py) uses random tensors. From that directory, in an isolated Python 3.10+ environment, install with `python -m pip install -e ".[dev]"`. The example entry is `python examples/minimal_dpp_hybrid_resnet.py` and the test command is `python -m pytest`. These commands were not executed during archival.

## Open questions

What happens if a neuron discarded on task A is exactly what task B needs? Can a growing network recover the capacity without forgetting what it learned? Continual learning after training remains an open goal. The experiments here concern structural change during training.

The original experiment outputs exceeded 70 GB and I deleted them. No dataset or trained weights are included. Historical numbers cannot all be independently verified. Legacy CT naming does not establish image modality. Research and education only. Do not use this project for diagnosis or upload patient data.

[Discuss ideas in English or Chinese](https://github.com/DengLinWarehouse/lnn-thesis/discussions) · [Contribution guide](CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Prior licenses and notices](NOTICE)
