#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Script to test dataset image access performance.
It sequentially accesses the n-th items of a specified dataset,
measures retrieval time, and displays images with OpenCV.
"""

import argparse
import time
import cv2
import numpy as np
from pathlib import Path
from pprint import pprint

from loguru import logger

from lerobot.datasets.lerobot_dataset import LeRobotDataset


VISUALIZE = True

def to_hwc_uint8_numpy(chw_float32_torch):
    """Convert a PyTorch tensor to an OpenCV-compatible numpy array."""
    import torch
    assert chw_float32_torch.dtype == torch.float32
    assert chw_float32_torch.ndim == 3
    c, h, w = chw_float32_torch.shape
    assert c < h and c < w, f"Expected channel-first image, got {chw_float32_torch.shape}"
    hwc_uint8_numpy = (chw_float32_torch * 255).type(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return hwc_uint8_numpy


def test_dataset_images(dataset_path, episode_index=0, max_frames=None):
    """
    Test dataset image access performance.

    Args:
        dataset_path (str): Path to the dataset.
        episode_index (int): Episode index to test.
        max_frames (int): Max number of frames to test; None means all.
    """

    # Load dataset
    logger.info(f"Loading dataset: {dataset_path}")
    dataset = LeRobotDataset(dataset_path)

    # Get episode start and end indices
    from_idx = dataset.episode_data_index["from"][episode_index].item()
    to_idx = dataset.episode_data_index["to"][episode_index].item()

    logger.info(f"Episode {episode_index} range: {from_idx} to {to_idx}")
    logger.info(f"Dataset camera keys: {dataset.meta.camera_keys}")
    logger.info(f"Dataset features:")
    pprint(dataset.meta.features)

    # Determine number of frames to test
    total_frames = to_idx - from_idx
    if max_frames:
        test_frames = min(max_frames, total_frames)
    else:
        test_frames = total_frames

    logger.info(f"Testing {test_frames} frames")

    # Collect timing stats
    access_times = []

    # Access frames sequentially
    for i in range(test_frames):
        frame_index = from_idx + i

        # Measure data access time
        start_time = time.perf_counter()
        frame_data = dataset[frame_index]
        access_time = time.perf_counter() - start_time
        breakpoint()
        access_times.append(access_time)

        logger.info(f"Frame {i} (index {frame_index}): access time = {access_time*1000:.2f}ms")

        if VISUALIZE:

            # Show images (if camera data is present)
            for cam_key in dataset.meta.camera_keys:
                if cam_key in frame_data:
                    # Convert image format for display
                    image = to_hwc_uint8_numpy(frame_data[cam_key])

                    # Display image
                    cv2.imshow(f'{cam_key}', image)

                    logger.info(f"  - {cam_key}: shape={image.shape}, dtype={image.dtype}")

            # Wait for key or short delay to view
            key = cv2.waitKey(100) & 0xFF  # wait 100ms
            if key == ord('q'):  # press 'q' to quit
                logger.info("User interrupted test")
                break

    # Compute statistics
    if access_times:
        avg_time = np.mean(access_times)
        min_time = np.min(access_times)
        max_time = np.max(access_times)

        logger.info(f"\nAccess time statistics:")
        logger.info(f"  Average: {avg_time*1000:.2f}ms")
        logger.info(f"  Min: {min_time*1000:.2f}ms")
        logger.info(f"  Max: {max_time*1000:.2f}ms")
        logger.info(f"  Total frames: {len(access_times)}")

    if VISUALIZE:
        cv2.destroyWindow("OpenCV")


def test_dataloader_performance(dataset_path, episode_index=0, batch_size=32, num_workers=0):
    """
    Test performance of loading data with a DataLoader.

    Args:
        dataset_path (str): Path to the dataset.
        episode_index (int): Episode index to test.
        batch_size (int): Batch size.
        num_workers (int): Number of worker processes.
        max_frames (int): Max frames to test; None means all.
    """
    import torch
    
    fps = 15
    delta_timestamps = {f"observation.images.{key}":[t / fps for t in range(0, -1, -1)] for key in ["head_rgb", "right_wrist_rgb", "left_wrist_rgb"]}
    delta_timestamps.update({f"observation.state.{key}": [t / fps for t in range(0, -1, -1)] for key in ["left_ee_pose", "right_ee_pose"]})
    delta_timestamps.update({f"action.{key}": [t / fps for t in range(32)] for key in ["left_ee_pose", "right_ee_pose"]})
    # Load dataset
    logger.info(f"Loading dataset: {dataset_path}")
    dataset = LeRobotDataset(dataset_path,delta_timestamps = delta_timestamps)

    logger.info(f"Dataset camera keys: {dataset.meta.camera_keys}")
    logger.info(f"Using batch_size={batch_size}, num_workers={num_workers}")
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,  # set True if needed
        shuffle=True, 
    )

    # Collect timing stats
    batch_times = []
    total_items = 0

    # Iterate over dataloader
    start_time = time.perf_counter()
    for batch_idx, batch in enumerate(dataloader):
        batch_time = time.perf_counter() - start_time
        batch_times.append(batch_time)
        batch_size_actual = len(batch['index'])
        total_items += batch_size_actual
        
        logger.info(f"Batch {batch_idx}: load time = {batch_time*1000:.2f}ms, batch size = {batch_size_actual}")
            
        start_time = time.perf_counter()
    
    # Compute statistics
    if batch_times:
        avg_batch_time = np.mean(batch_times)
        min_batch_time = np.min(batch_times)
        max_batch_time = np.max(batch_times)
        total_time = np.sum(batch_times)
        
        logger.info(f"\nDataLoader performance statistics:")
        logger.info(f"  Total time: {total_time*1000:.2f}ms")
        logger.info(f"  Average per batch: {avg_batch_time*1000:.2f}ms")
        logger.info(f"  Min per batch: {min_batch_time*1000:.2f}ms")
        logger.info(f"  Max per batch: {max_batch_time*1000:.2f}ms")
        logger.info(f"  Total items: {total_items}")
        logger.info(f"  Average per sample: {total_time*1000/total_items:.2f}ms")


def main():
    parser = argparse.ArgumentParser(description="Test dataset image access performance")
    parser.add_argument("--dataset-path", type=str, required=True, 
                        help="Dataset path (e.g., lerobot/aloha_static_coffee)")
    parser.add_argument("--episode-index", type=int, default=0,
                        help="Episode index to test (default: 0)")
    parser.add_argument("--max-frames", type=int, 
                        help="Max number of frames to test (default: all)")
    parser.add_argument("--test-dataloader", action="store_true",
                        help="Use DataLoader to test performance instead of direct access")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for DataLoader (default: 64)")
    parser.add_argument("--num-workers", type=int, default=8,
                        help="Number of DataLoader worker processes (default: 0)")

    args = parser.parse_args()

    if args.test_dataloader:
        test_dataloader_performance(
            dataset_path=args.dataset_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        test_dataset_images(
            dataset_path=args.dataset_path,
            episode_index=args.episode_index,
            max_frames=args.max_frames
        )


if __name__ == "__main__":
    main()
