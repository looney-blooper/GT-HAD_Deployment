import numpy as np
import celery
import os

from app.train import train
from app.pre_process import preprocess_data
from app.post_process import postprocess_results

celery_app = celery.Celery(
    'task',
    broker='redis://redis:6379/0',
    backend='redis://redis:6379/0'
)

@celery_app.task(bind="True")
def ProcessHSIScene(self, file_path):
    """
    Task that runs the full GT-HAD pipeline:
    Load -> Train (150 epochs) -> Inference -> Return Map
    """
    print(f"[Task {self.request.id}] Processing file: {file_path}")

    try:
        ds, patches_np, gt_map, info = preprocess_data(file_path=file_path)
    except Exception as e:
        return {
            "status" : "failed",
            "error" : str(e),
        }
    
    self.update_state(state='TRAINING', meta={'info': 'Running 150-epoch optimization...'})
    print(f"[Task {self.request.id}] Starting Optimization...")

    net, match_vec = train(
        ds = ds,
        patches_np = patches_np,
        info = info, 
        end_iter = 150, 
    )

    self.update_state(state='INFERENCE', meta={'info': 'Generating Anomaly Map...'})
    print(f"[Task {self.request.id}] Running Inference...")

    print("Post Processing the scene")
    results = postprocess_results(
        net = net,
        patches_np = patches_np,
        match_vec = match_vec,
        info = info,
        gt_map = gt_map,
    )

    if os.path.exists(file_path):
        os.remove(file_path)

    return {
        "status" : "completed",
        "anomaly_map" : results["anomaly_map"].tolist(),
        "auc" : results.get("auc", 0.0),
    }
