import pytest
import torch
from airllm.native_pipeline import WayraOlmoePipeline


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_wayra_olmoe_pipeline_initialization():
    pipeline = WayraOlmoePipeline(use_gpu=True)
    assert pipeline.handle is not None
    # Building without layers raises error
    with pytest.raises(RuntimeError, match="Failed to build"):
        pipeline.build()
    pipeline.close()
