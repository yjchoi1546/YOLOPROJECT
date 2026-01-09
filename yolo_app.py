# 표준 라이브러리
import os
import io
# FastAPI 및 관련 라이브러리
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
# 이미지 처리 라이브러리
from PIL import Image
# YOLO 객체 탐지 라이브러리
from ultralytics import YOLO

# 데이터 처리 라이브러리
## import pandas as pd
## import numpy as np

# PyTorch 및 torchvision (딥러닝 프레임워크)
import torch
## import torchvision.transforms as transforms
## import torchvision.models as models

from typing import List # 타입 힌트
from contextlib import asynccontextmanager # lifespan 사용을 위한 import

##################
# 과제 내용
# 1. FastAPI에 "/yolo" 라우터를 만든다. - 이미지를 input으로 받아야 함
# 2. "/yolo"라우터에 이미지를 넣는다.
# 3-1. FastAPI는 이미지를 받으면 YOLO로 예측한다.
# 3-2. 예측한 결과 중 boxes에서 data를 추출한 후 그 값을 반환한다.
##################

####
# 우선 환경변수, 기본 설정 진행 ##
# os.getenv 는 환경변수의 값을 가져오는 함수
DEVICE = "cuda" if torch.cuda.is_available() else "cpu" # gpu 쓸거면 사용
MODEL_PATH = os.getenv("MODEL_PATH", "model/yolo11n.pt") # 모델 경로 설정
TITLE = os.getenv("APP_TITLE", "yolo11n FastAPI Inference") # 타이틀 설정
VERSION = os.getenv("APP_VERSION", "1.0.0") # 보통 1.0 버전으로 시작한다.
####

# 모델 인스턴스를 저장할 전역 변수
model_instance = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    애플리케이션 시작 및 종료 이벤트를 처리하는 핸들러
    """
    global model_instance
    print("모델 로딩 중...")
    model_instance = YOLO(MODEL_PATH)
    yield  # 애플리케이션이 요청을 처리할 준비가 되었음을 알림
    print("애플리케이션 종료, 모델 인스턴스 해제")
    model_instance = None # 메모리에서 모델 인스턴스 해제

# ----------- 모델 불러오기 ---------------#

## FastAPI 인스턴스를 생성하고 , YOLO 모델을 불러온다.
app = FastAPI(title = TITLE, version= VERSION, lifespan=lifespan)

# ---------------------------------------#

# ----------- 상대방에게 전달할시 데이터 타입 정의 ---------------# 

## 예측 결과를 반환할 데이터 타입을 정의함.

class PredictResponse(BaseModel):
    name: List[str] # 추가로 강아지인지, 고양이인지 알고 싶으면 이렇게 name 추가 # 여러 객체를 받을려면 리스트로 받아야한다
    data: list # boxes.data 값을 리스트로 반환함.

# ----------- /yolo 라우터 생성 ---------------#

# 한 장의 이미지를 input으로 받고,
# YOLO로 예측하고,
# boxes.data를 반환

@app.post("/yolo", response_model = PredictResponse) # POST 로 요청받을 때, API 엔드포인트 정의
async def predict(file: UploadFile = File(...)): # 이미지를 input 으로 받기 # 여기서 async 는 비동기 함수로써, 이미지 파일을 HTTP 요청에서 읽어옴.
    if not model_instance:
        return {"error": "모델이 로드되지 않았습니다."}, 500


    image = Image.open(io.BytesIO(await file.read())) # 이미지 처리를 위해서 BytesIO로 읽는데, 이건 그냥 외워서 친거라서 이유를 잘 모르겠음
    results = model_instance(image) # 전역 모델 인스턴스 사용
    result = results[0] # 예측 결과 리스트에서 첫 번째(이미지 하나에 대한) 결과를 선택함
    boxes = result.boxes # 예측 결과에서 객체 탐지 박스 정보를 가져옴
    data = boxes.data.tolist() # 박스 정보를 tensor에서 파이썬 리스트로 변환함.
    # why? FastAPI 응답은 tensor 타입을 지원하지 않고 파이썬의 기본 타입(리스트나 딕셔너리 형태)만 지원하기 때문에 리스트로 변환하면 클라이언트가 쉽게 데이터를 활용할 수 있음.
    # 쉽게 말해서 그냥 안전하게 보낼려고 쓰는거
    names = result.names # yolo11n 모델이 찾을 수 있는 객체 딕셔너리
    name_list = [names[int(idx)] for idx in boxes.cls]
    return PredictResponse(data=data, name=name_list)


# 여러 이미지를 받고 싶으면

# @app.post("/yolo", response_model=List[PredictResponse])
# async def predict(files: List[UploadFile] = File(...)):
#     responses = []
#     for file in files:
#         image = Image.open(io.BytesIO(await file.read()))
#         results = model(image)
#         result = results[0]
#         boxes = result.boxes
#         data = boxes.data.tolist()
#         names = result.names
#         name_list = [names[int(idx)] for idx in boxes.cls]
#         responses.append(PredictResponse(data=data, name=name_list))
#     return responses