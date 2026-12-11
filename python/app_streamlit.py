"""Streamlit 데모 (PC용 백업 시연 + 단계별 결과 확인 도구)

모바일 앱과 같은 Python 파이프라인을 사용한다. 보고서용 단계별 그림을 뽑을 때도 쓸 수 있다.

실행:  streamlit run app_streamlit.py
"""
from pathlib import Path
import base64
import hashlib
import streamlit.components.v1 as components

import cv2
import numpy as np
import streamlit as st

from scanner import scan_frame
from scanner.enhance import MODES, enhance
from scanner.warp import warp_document
from scanner.enhance import clean_text
from scanner.detect import find_paper_border

st.set_page_config(page_title="네모네모 스캐너", layout="wide")
st.title("네모네모 문서 스캐너")

file = st.file_uploader("문서 사진을 올려주세요", type=["jpg", "jpeg", "png"])
mode = st.sidebar.selectbox("화질 모드", ("text", *MODES),
                            format_func=lambda m: "글자 보정" if m == "text" else m)

if file is None:
    samples = sorted((Path(__file__).resolve().parents[1] / "data" / "golden").glob("*.jpg"))
    if not samples:
        st.stop()
    sample = st.selectbox("샘플 문서로 체험하기", samples, format_func=lambda path: path.stem)
    photo = sample.read_bytes()
else:
    photo = file.getvalue()

if photo:
    img = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("사진을 열 수 없어요. 다른 JPG 또는 PNG 파일을 선택해 주세요.")
        st.stop()
    fr = scan_frame(img)

    c1, c2, c3 = st.columns(3)
    c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="원본", width="stretch")
    c2.image(fr.edges, caption="엣지", width="stretch")

    # 앱(scanner.dart detectForCapture)과 같은 순서: 기본 검출 먼저, 실패할 때만 보조 검출
    corners = fr.corners_full if fr.corners is not None else find_paper_border(img)
    photo_id = hashlib.sha256(photo).hexdigest()
    if st.checkbox("프레임 직접 조절"):
        h, w = img.shape[:2]
        bounds = np.array([max(1, w-1), max(1, h-1)])
        initial = corners / bounds if corners is not None else np.array([[0,0],[1,0],[1,1],[0,1]])
        scale = min(1, 1000 / max(h,w))
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        editor = components.declare_component("crop_editor", path=str(Path(__file__).parent.resolve() / "crop_editor"))
        st.caption("사진의 네 점을 문서 모서리로 끌어 놓고 프레임 적용을 누르세요.")
        selection = editor(photo=base64.b64encode(cv2.imencode(".jpg", small)[1]).decode(),
                           points=initial.tolist(), key="crop-"+photo_id, default=None)
        if selection is not None:
            quad = np.asarray(selection, np.float32) * bounds
            quad = quad.astype(np.float32)
            if quad.shape != (4,2) or not cv2.isContourConvex(quad) or cv2.contourArea(quad, oriented=True) < 16:
                st.warning("네 점이 교차하지 않도록 모서리를 다시 맞춰 주세요.")
                st.stop()
            corners = quad
    if corners is None:
        c3.info("테두리를 찾지 못해 사진 전체를 사용합니다.")
        warped = img
    else:
        overlay = img.copy()
        cv2.polylines(overlay, [corners.astype(np.int32)], True, (0, 255, 0), max(3, img.shape[1] // 300))
        c3.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="검출된 문서", width="stretch")

        warped = warp_document(img, corners)
    result = clean_text(warped) if mode == "text" else enhance(warped, mode)
    st.subheader("스캔 결과")
    rotation = st.selectbox("시계 방향 회전", [0, 90, 180, 270], format_func=lambda angle: f"{angle}°")
    result = np.ascontiguousarray(np.rot90(result, -(rotation // 90)))
    st.image(result if result.ndim == 2 else cv2.cvtColor(result, cv2.COLOR_BGR2RGB), width="stretch", output_format="PNG")
    ok, buf = cv2.imencode(".jpg", result)
    st.download_button("다운로드", buf.tobytes(), file_name=f"scan_{mode}.jpg", mime="image/jpeg")
    _, png = cv2.imencode(".png", result)
    st.download_button("무손실 PNG 다운로드", png.tobytes(), file_name=f"scan_{mode}.png", mime="image/png")
