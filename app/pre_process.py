import tensorflow as tf
import numpy as np
import scipy.io as sio
from typing import Tuple, Dict

from app.model.block_tf import BlockEmbeddingTF



def preprocess_data(
        file_path : str,
        patch_size : int = 3,
        patch_stride : int = 3,
        batch_size : int = 64,
        seed : int = 42
) -> Tuple[tf.data.Dataset, np.ndarray, np.ndarray, Dict]:
    """
    Loads HSI data, normalizes it, extracts patches, and creates a TF Dataset.
    
    Returns:
        ds: The shuffled and batched tf.data.Dataset for training.
        patches_np: The raw numpy patches (needed for inference/search).
        gt_map: The ground truth anomaly map.
        info: A dictionary containing metadata (H, W, bands, num_blocks).
    """

    #Load Data
    mat = sio.loadmat(file_path)
    img_np = mat["data"] # shape : (H, W, Bands)
    gt_map = mat["map"] # shape : (H, W)

    H, W, Bands = img_np.shape

    #Normalize Data
    img_norm = img_np.astype(np.float32)
    img_norm -= img_norm.min()
    mx = img_norm.max()
    if mx > 0:
        img_norm /= mx

    #Extract Patches
    img_tf = tf.expand_dims(tf.convert_to_tensor(img_norm, dtype=tf.float32), axis=0) # shape : (1, H, W, Bands)

    block_size = patch_size * patch_stride
    block_embed = BlockEmbeddingTF(
        patch_h = block_size,
        patch_w = block_size,
        stride_h = patch_stride,
        stride_w = patch_stride,
        padding = 'SAME'
    )

    patches_batched, _ = block_embed.extract(img_tf) # shape : (1, N, ph, pw, C)
    patches_np = patches_batched.numpy()[0]
    num_blocks = patches_np.shape[0]


    #Create TF Dataset
    indices = np.arrange(num_blocks, dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((patches_np, patches_np, indices ))
    ds = ds.shuffle(buffer_size=num_blocks, seed = seed)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    info = {
        "H": H,
        "W": W,
        "bands": Bands,
        "num_blocks": num_blocks,
        "patch_h" : patches_np.shape[1],
        "patch_w" : patches_np.shape[2],
    }

    return ds, patches_np, gt_map, info