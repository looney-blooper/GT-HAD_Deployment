import tensorflow as tf
import numpy as np
import time
from typing import Tuple

from app.model.block_tf import BlockFoldTF, BlockEmbeddingTF
from app.model.block_search_tf import BlockSearchTF
from app.model.gtblock_tf import NetTF


def train(
        ds : tf.data.Dataset,
        patches_np : np.ndarray,
        info : dict,
        end_iter : int = 150,
        search_iter : int = 25,
        learning_rate : int = 1e-3,
        patch_size : int = 3,
        patch_stride : int = 3,
) -> Tuple[tf.keras.Model, tf.Tensor]:
    
    """
    Runs the scene-specific optimization (training loop).
    
    Returns:
        net: The trained GT-HAD model.
        match_vec: The final gating vector [N] (0=AFB, 1=BFB).
    """

    bands = info['bands']
    embed_dim = 64

    #Iniitalize the model
    Net = NetTF(
        in_chans = bands,
        embed_dim = embed_dim,
        patch_size = patch_size,
        patch_stride = patch_stride,
        mlp_ratio = 2.0,
        attn_drop = 0.0,
        drop = 0.0,
        proj_ratio = 4,
    )

    #Optimizer n Loss Functions 
    optimizer = tf.keras.optimizers.Adam(learning_rate = learning_rate)
    mse_loss = tf.keras.losses.MeanSquaredError()

    block_size = patch_size * patch_stride
    block_embed = BlockEmbeddingTF(
        patch_h = block_size,
        patch_w = block_size,
        stride_h = patch_stride,
        stride_w = patch_stride,
        padding = 'SAME'
    )

    patches_tf = tf.convert_to_tensor(
        patches_np
    )
    num_block = info['num_blocks']
    block_query = tf.reshape(patches_tf, (num_block, -1)) # shape : [N, ph*pw*C]

    block_search = BlockSearchTF(
        block_embedding = block_embed,
        block_query = block_query,
    )
    block_fold = BlockFoldTF()

    #Iniitiate State
    dummy_in = tf.zeros((1, block_size, block_size, bands), dtype=tf.float32)
    _ = Net(dummy_in, block_idx = tf.constant([0], dtype = tf.int32), match_vec = tf.zeros([num_block], dtype=tf.float32))

    search_matrix = np.zeros((num_block, info['patch_h'], info['patch_w'], bands), dtype=np.float32)
    match_vec = tf.zeros([num_block], dtype=tf.float32)

    #Training Loop
    print(f"Starting Training for {end_iter} iterations...")
    start_time = time.time()

    for iter in range(1,end_iter +1):
        search_flag = (iter % search_iter == 0 and iter!=end_iter)
        epoch_loss = 0.0
        step_count = 0

        #For a Batch
        for (gt_batch, in_batch, idx_batch) in ds:
            with tf.GradientTape() as tape:
                out = Net(
                    in_batch, 
                    block_idx = idx_batch,
                    match_vec = match_vec,
                    training = True,
                )
                loss = mse_loss(gt_batch, out)

            grads = tape.gradient(loss, Net.trainable_variables)
            optimizer.apply_gradients(zip(grads, Net.trainable_variables))

            epoch_loss += float(loss.numpy())
            step_count += 1
                
            if search_flag:
                out_np = out.numpy()
                for local_i, global_idx in enumerate(idx_batch.numpy()):
                    search_matrix[int(global_idx)] = out_np[local_i]


        if search_flag:
            search_batched = tf.convert_to_tensor(
                np.expand_dims(search_matrix, axis = 0), dtype=tf.float32
            )
            match_vec = block_search.compute_match_vec_from_batched_search_matrix(
                search_matrix_batched=search_batched,
                info=info,
                orig_H=info['H'],
                orig_W=info['W'],
            )
            print(f"Iter {iter}: match_vec updated. Sum={int(tf.reduce_sum(match_vec).numpy())}")

    print(f"Training finished in {time.time() - start_time:.2f}s")
    
    return Net, match_vec