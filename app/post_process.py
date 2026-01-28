import tensorflow as tf
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


from app.model.block_tf import BlockFoldTF

def postprocess_results(
    net : tf.keras.Model,
    match_vec : tf.Tensor,
    patches_np : np.ndarray,
    info : dict,
    gt_map : np.ndarray = None,
    batch_size : int = 64,
    spatial_smooth_k : int = 3, 
) -> dict :
    """
    Runs inference, computes the residual map, applies spatial smoothing, and calcs AUC.
    """

    block_fold = BlockFoldTF()

    #Create Inference Dataset
    num_blocks = info['num_blocks']
    indices = np.arange(num_blocks, dtype = np.int32)
    ds_infer = tf.data.Dataset.from_tensor_slices((patches_np, patches_np, indices)).batch(batch_size)

    residual_blocks = []

    #Inference Loop
    for (_, in_batch, idx_batch) in ds_infer:
        out = net(
            in_batch,
            block_idx = idx_batch,
            match_vec = match_vec,
            training = False,
        )

        res = tf.square(in_batch - out)

        res_spec_avg = tf.reduce_mean(res, axis = -1, keepdims = True) #shape : [B, ph,pw,1]

        res_smoothed = tf.nn.avg_pool2d(
            res_spec_avg,
            ksize = spatial_smooth_k,
            strides = 1,
            padding = 'SAME',
        )
        residual_blocks.append(res_smoothed)

    #Fold blocks back to Image
    residual_blocks_all = tf.concat(residual_blocks, axis = 0)
    search_matrix_res  = tf.expand_dims(residual_blocks_all, axis = 0) # shape : [N, ph, pw, 1]

    recon_residual = block_fold.fold(search_matrix_res, info, orig_H=info['H'], orig_W=info['W'])
    residual_map = recon_residual.numpy()[0, :, :, 0]
    
    # 4. Normalize Map
    residual_map -= residual_map.min()
    mx = residual_map.max()
    if mx > 0:
        residual_map /= mx
        
    # 5. Calculate Metrics (if GT provided)
    results = {"anomaly_map": residual_map}
    if gt_map is not None:
        auc = roc_auc_score(gt_map.flatten().astype(int), residual_map.flatten())
        fpr, tpr, _ = roc_curve(gt_map.flatten().astype(int), residual_map.flatten())
        results["auc"] = auc
        results["fpr"] = fpr
        results["tpr"] = tpr
        print(f"Final AUC: {auc:.4f}")
        
    return results