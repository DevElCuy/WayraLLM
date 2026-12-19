import pytest
import torch
from unittest.mock import patch
from airllm.utils import clean_device_memory, clean_memory


def test_clean_device_memory_flushes_cuda_without_gc():
    with patch("gc.collect") as mock_gc, \
         patch("torch.cuda.empty_cache") as mock_empty_cache, \
         patch("torch.cuda.is_available", return_value=True):
        clean_device_memory(torch.device("cuda:0"))
        mock_empty_cache.assert_called_once()
        mock_gc.assert_not_called()


def test_clean_memory_calls_gc_and_clean_device_memory():
    with patch("gc.collect") as mock_gc, \
         patch("torch.cuda.empty_cache") as mock_empty_cache, \
         patch("torch.cuda.is_available", return_value=True):
        clean_memory()
        mock_gc.assert_called_once()
        mock_empty_cache.assert_called_once()
