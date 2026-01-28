from fastapi import FastAPI, UploadFile, File, HTTPException
from celery.result import AsyncResult
from app.task import celery_app, ProcessHSIScene

import shutil
import os
import uuid

app = FastAPI(
    tittle = "GT-HAD Anomaly Detection API"
)

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/detect")
async def start_detection(file: UploadFile = File(...)):
    """
    Uploads a HSI (.mat) file and starts the backgound task
    """

    unique_filename = f"{uuid.uuid4()}_{file.filename}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {str(e)}")
    

    abs_path = os.path.abspath(file_path)
    task = ProcessHSIScene.delay(abs_path)

    return {
        "task_id" : task.id,
        "status" : "queued",
        "detail" : "File uploaded, training started"
    }


@app.get("/status/{task_id}")
async def get_status(task_id : str):
    """
    Check the status of training task
    """
    task_result = AsyncResult(task_id, app=celery_app)
    response = {
        "task_id" : task_id,
        "status" : task_result.state,
    }

    if task_result.state == 'PENDING':
        response["info"] = "Task is pending execution."
    elif task_result.state in ['STARTED',"TRAINING","INFERENCE"]:
        response["info"] = task_result.info.get('info', 'Processing...')
    elif task_result.state == 'SUCCESS':
        response["status"] = "completed"
        response["result"] = task_result.result
    elif task_result.state == 'FAILURE':
        response["error"] = str(task_result.info)

    return response